"""E018. Shift hull with independent frame-wise sigma, gain and offset intervals."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd

import numpy as np

from ._witness import E, I, P, Q, ceil, tables

__all__ = ["Frame", "interval", "audit", "limit_step"]
FULL = (-.5, .5)
D = 1 << 20      # outward gain grid and proposal scale
SUB = 256        # subcell shift precision 1/(32*256)


def _pair(bounds, low, high):
    lo, hi = (F(str(v)) for v in bounds)
    if not low <= lo <= hi <= high:
        raise ValueError("calibration box outside supported range")
    return lo, hi


@dataclass(frozen=True)
class Frame:
    """Bounds for one frame, parsed as decimal strings or exact rationals."""
    sigma: tuple = (".73", ".77")
    gain: tuple = (".98", "1.02")
    offset: tuple = ("-.01", ".01")

    def __post_init__(self):
        for name, lo, hi in (("sigma", F(".70"), F(".85")), ("gain", F(".8"), F("1.2")),
                             ("offset", F("-.2"), F(".2"))):
            object.__setattr__(self, name, _pair(getattr(self, name), lo, hi))


DEFAULT = Frame()


def _ratio(x):
    if hasattr(x, "as_integer_ratio"):
        a, b = x.as_integer_ratio()
        return F(int(a), int(b))
    if isinstance(x, (np.integer, int)):
        return F(int(x))
    return F(x)


def _read(y, z, eps):
    eps = _ratio(eps)
    if not 0 <= eps <= F(1, 4) or not 1 <= len(y) == len(z) <= 17:
        raise ValueError("budget or window length")
    def frame(seq):
        exact = [_ratio(x)*E for x in seq]
        if any(abs(x) > 2*E for x in exact):
            raise ValueError("sample range")
        return np.array([round(x) for x in exact], dtype=I)
    return frame(y), frame(z), ceil(E*eps)+1


def _strips(y, z, noise, first, second):
    """Assume first is sharper. Return None if this ordering is impossible."""
    v0 = max(F(0), (second.sigma[0]**2-first.sigma[1]**2)/2)
    v1 = (second.sigma[1]**2-first.sigma[0]**2)/2
    if v1 < v0:
        return None
    b, a, norm, err = tables(len(y), first.sigma[0]**2, v0, v1)
    center = a @ y
    radius = (err * ceil(D*first.gain[1]) + D-1)//D
    low = (center-noise*norm)//P - radius
    high = (center+noise*norm+P-1)//P + radius
    # Last entry encodes c_first - lambda*c_second, shared by all projections.
    low = np.pad(low, ((0, 0), (0, 0), (0, 1)), constant_values=(E*first.offset[0])//1)
    high = np.pad(high, ((0, 0), (0, 0), (0, 1)), constant_values=ceil(E*first.offset[1]))
    target = b @ z
    zp = np.append((target+P-1)//P + noise, ceil(E*second.offset[1])) - E//2
    zm = np.append(target//P - noise, (E*second.offset[0])//1) - E//2
    gl = (D*first.gain[0]/second.gain[1])//1
    gh = ceil(D*first.gain[1]/second.gain[0])
    if len(low) == 1:
        low = np.repeat(low, 2, axis=0)
        high = np.repeat(high, 2, axis=0)
    # Quick necessary check: intervals for the common intercept must overlap.
    l = np.minimum(low[:, :-1], low[:, 1:])
    h = np.maximum(high[:, :-1], high[:, 1:])
    l = np.minimum(l[:-1], l[1:]) - (np.maximum(zp*gl, zp*gh)+D-1)//D
    h = np.maximum(h[:-1], h[1:]) - np.minimum(zm*gl, zm*gh)//D
    mask = l.max(axis=-1) <= h.min(axis=-1)
    return low, high, zp, zm, gl, gh, mask, v0, v1


def _reduce(x, y, d):
    if d < 0:
        x, y, d = -x, -y, -d
    g = gcd(x, y, d)
    return x//g, y//g, d//g


def _clip(poly, a, b, c):
    """Exact homogeneous polygon clipping by a*w + b*lambda + c <= 0."""
    out = []
    prev = poly[-1]
    p = a*prev[0]+b*prev[1]+c*prev[2]
    for cur in poly:
        v = a*cur[0]+b*cur[1]+c*cur[2]
        if p*v < 0:
            out.append(_reduce(*(p*t-v*s for s, t in zip(prev, cur))))
        if v <= 0:
            out.append(cur)
        p, prev = v, cur
    return out


def _possible(spec, j, k, start=0, end=SUB, trace=None):
    """Outer LP relaxation on one closed shift x heat rectangle."""
    low, high, zp, zm, gl, gh = spec[:6]
    block = slice(k, k+2)
    def endpoints(arr, which):
        v, w = arr[block, j], arr[block, j+1]
        return which((SUB-start)*v+start*w, (SUB-end)*v+end*w)
    lower = endpoints(low, np.minimum)//SUB
    upper = (endpoints(high, np.maximum)+SUB-1)//SUB
    poly = [(0, gl, D), (D, gl, D), (D, gh, D), (0, gh, D)]
    for _ in range(16):
        # Rounding the trial center affects cut selection only.
        r = sum(x*D//d for x, _, d in poly)//len(poly)
        g = sum(y*D//d for _, y, d in poly)//len(poly)
        l = (D-r)*lower[0]+r*lower[1]-g*zp
        h = (D-r)*upper[0]+r*upper[1]-g*zm
        i, u = int(np.argmax(l)), int(np.argmin(h))
        if l[i] <= h[u]:
            return True
        c = int(lower[0, i])-int(upper[0, u])
        a = int(lower[1, i])-int(upper[1, u])-c
        b = int(zm[u])-int(zp[i])
        if trace is not None:
            trace.append((i, u, a, b, c))
        new = _clip(poly, a, b, c)
        if not new:
            return False
        if new == poly:
            return True
        poly = new
    return True  # no exclusion without a proof


def _branch(spec):
    if spec is None:
        return None
    possible_heat = [np.flatnonzero(col).tolist() for col in spec[6].T]
    def feasible(j, start, end):
        return any(_possible(spec, j, k, start, end) for k in possible_heat[j])
    bounds = []
    for right in (False, True):
        cells = range(Q-1, -1, -1) if right else range(Q)
        for j in cells:
            if possible_heat[j] and feasible(j, 0, SUB):
                break
        else:
            return None
        a, b = 0, SUB
        while b-a > 1:
            mid = (a+b)//2
            if right:
                if feasible(j, mid, SUB):
                    a = mid
                else:
                    b = mid
            elif feasible(j, 0, mid):
                b = mid
            else:
                a = mid
        bounds.append(((j-Q//2)*SUB + (b if right else a))/(Q*SUB))
    return tuple(bounds) if bounds[0] <= bounds[1] else None


def interval(y, z, eps, first=DEFAULT, second=DEFAULT):
    """Closed outer hull in pixels for z_i = g2*A2(i+d)+c2+error. No clipping."""
    if not isinstance(first, Frame) or not isinstance(second, Frame):
        raise TypeError("pass Frame instances")
    try:
        x, v, noise = _read(y, z, eps)
        forward = _branch(_strips(x, v, noise, first, second))
        reverse = _branch(_strips(v, x, noise, second, first))
        if reverse is not None:
            reverse = (-reverse[1], -reverse[0])
        if first.sigma == second.sigma and first.sigma[0] == first.sigma[1]:
            if forward is None or reverse is None:
                return FULL
            lo, hi = max(forward[0], reverse[0]), min(forward[1], reverse[1])
            return (lo, hi) if lo <= hi else FULL
        found = [p for p in (forward, reverse) if p is not None]
        if found:
            return min(p[0] for p in found), max(p[1] for p in found)
    except (ArithmeticError, TypeError, ValueError):
        pass
    return FULL


def audit(y, z, eps, d, first=DEFAULT, second=DEFAULT):
    """Inspect the tests on a closed subcell containing d, without the fast mask."""
    x, v, noise = _read(y, z, eps)
    t = _ratio(d)
    if abs(t) > F(1, 2):
        raise ValueError("shift outside support")
    rows = []
    for s, a, b, f, g in ((1, x, v, first, second), (-1, v, x, second, first)):
        spec = _strips(a, b, noise, f, g)
        if spec is None:
            continue
        pos = (s*t+F(1, 2))*Q
        j = min(Q-1, pos//1)
        edge = (pos-j)*SUB
        for k in range(len(spec[6])):
            cuts = []
            kept = _possible(spec, j, k, edge//1, ceil(edge), cuts)
            rows.append(dict(order=s, cell=j, heat_piece=k, kept=kept, cuts=cuts))
    return rows


def limit_step(proposal, bounds):
    """Cap at the endpoint nearest zero, with the sign convention of interval()."""
    l, h = bounds
    if 0 < l <= h <= .5 and proposal > 0:
        return min(proposal, l)
    if -.5 <= l <= h < 0 and proposal < 0:
        return max(proposal, h)
    return 0.
