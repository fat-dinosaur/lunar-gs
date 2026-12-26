"""Frozen support, invariant chord contrasts and a paired uncertainty certificate."""
from dataclasses import dataclass

import numpy as np

from geometry import DAYS, COUNTS, chords, orth


def design(p, mask=None, H=6.):
    """Use geometry only. Do not find alternative endpoints after applying the mask."""
    s = p.north
    C, idx = chords(s, H)
    if mask is None:
        mask = np.ones(len(s), dtype=bool)
    if mask.dtype != np.dtype(bool) or mask.shape != s.shape:
        raise ValueError("invalid common mask")
    valid = np.all(mask[idx], axis=1)
    idx = idx[valid]
    if len(idx) < max(.75*len(C), 8) or np.ptp(s[idx[:, 1]]) < 12:
        raise ValueError("insufficient common support")
    return C[valid], idx


def kernel(s, h):
    """Peano kernels at sample positions for each column of contrasts h."""
    h = np.asarray(h)
    if np.any(np.diff(s) <= 0) or not np.isfinite(h).all():
        raise ValueError("bad abscissa or contrast")
    mom = np.stack((np.ones_like(s), s))@h
    if np.max(abs(mom)) > 1e-11*max(1., np.max(abs(h))):
        raise ValueError("an unbounded affine term leaks into the score")
    return np.maximum(s[None, :]-s[:, None], 0.)@h


def support(s, h):
    """Sharp positive (and negative) support for |drift''| <= 1 m/km²."""
    k = kernel(s, h)
    u, v = k[:-1], k[1:]
    z = abs(u)+abs(v)
    w = np.where(u*v < 0., (u*u+v*v)/np.where(z > 0., z, 1.), z)
    return .5*np.diff(s)@w


def extremizer(s, h):
    """Integrate sign of the kernel twice, independently of the area formula."""
    k = kernel(s, h)
    edges = list(s)
    for x, y, a, b in zip(s[:-1], s[1:], k[:-1], k[1:], strict=True):
        if a*b < 0.:
            edges.append(x+(y-x)*a/(a-b))
    edges = np.sort(edges)
    left, right = edges[:-1], edges[1:]
    signs = np.sign(np.interp(.5*(left+right), s, k))
    f = .5*(np.maximum(s[:, None]-left, 0.)**2-np.maximum(s[:, None]-right, 0.)**2)@signs
    # Remove an arbitrary affine part for a more legible witness.
    return f-np.polyval(np.polyfit(s, f, 1), s)


@dataclass
class Profile:
    day: str
    shift: np.ndarray
    obs: np.ndarray
    unit: np.ndarray
    quad: np.ndarray
    padding: np.ndarray
    stats: dict
    kappa: float


def profile(p, shift, A, B, y, kappa, east_curve, *, mask=None, H=6.):
    """A, B are (knots, points) in m. shift in km, second derivatives in m/km².

    east_curve = (M_A, M_B) bounds |P_EE| within each interval. Both zero means
    the sampled model is itself the piecewise linear interpolant on this grid.
    """
    n, g = len(p.north), len(shift)
    if p.date not in DAYS or n != COUNTS[DAYS.index(p.date)]:
        raise ValueError("incorrect trajectory or point count")
    if (g < 2 or np.any(np.diff(shift) <= 0) or shift.ndim != 1 or
            not np.isfinite(shift).all() or 0. not in shift):
        raise ValueError("a sorted grid containing zero is required")
    if A.shape != (g, n) or B.shape != (g, n) or y.shape != (n,):
        raise ValueError("unexpected number of predictions/labels")
    if (len(east_curve) != 2 or min(kappa, *east_curve) < 0 or
            not np.isfinite([kappa, *east_curve]).all()):
        raise ValueError("invalid curvature bounds")
    C, idx = design(p, mask, H)
    keep = np.ones(n, dtype=bool) if mask is None else mask
    s, C = p.north[keep], C[:, keep]
    A, B, y = A[:, keep], B[:, keep], y[keep]
    if any(not np.isfinite(arr).all() for arr in (A, B, y)):
        raise ValueError("undefined prediction or label on locked support")
    m = len(C)
    a, b = C@(A-y).T, C@(B-y).T
    v = (2./m)*C@(B-A).T
    h = C.T@v
    obs = .5*np.sum(v*(b+a), axis=0)
    unit = support(s, h)
    half_lr = C@(.5*s**2)
    tri = half_lr@abs(v)
    if np.any(unit > tri+1e-10):
        raise ArithmeticError("inconsistent drift support")
    quad = np.mean(np.diff(b)**2-np.diff(a)**2, axis=0)
    padding = np.zeros(g-1)
    for residual, bound in zip((a, b), east_curve, strict=True):
        eta = bound*np.diff(shift)**2/4
        cap = np.maximum(abs(residual[:, 1:]), abs(residual[:, :-1]))+kappa*half_lr[:, None]
        padding += 2*eta*np.mean(cap, axis=0)+eta**2
    i = int(np.flatnonzero(shift == 0.)[0])
    P = orth(np.c_[np.ones_like(s), s])
    full = np.array([np.linalg.norm(P@(q[i]-y))/np.sqrt(len(s)) for q in (A, B)])
    stats = dict(triples=m, covered_km=np.ptp(p.north[idx[:, 1]]), points=len(s),
                 chord_rmse_m=[np.sqrt(np.mean(q[:, i]**2)) for q in (a, b)],
                 chord_median_abs_m=[np.median(abs(q[:, i])) for q in (a, b)],
                 projected_rmse_m=full, gap_m2=obs[i], radius_m2=kappa*unit[i],
                 triangle_radius_m2=kappa*tri[i], unit_support=unit[i])
    return Profile(p.date, shift, obs, unit, quad, padding, stats, kappa)


def bounds(m, radius, q, pad):
    """Enclose a quadratic gap +/- a convex drift radius on all knot intervals."""
    lo, hi = m-radius, m+radius

    def values(z, sign):
        t = np.clip(.5-np.diff(z)/(2*np.where(q != 0., q, 1.)), 0., 1.)
        candidate = z[:-1]+t*np.diff(z)+q*t*(t-1.)
        return sign*pad+sign*np.maximum.reduce([sign*v for v in (z[:-1], z[1:], candidate)])

    return np.array([min(values(lo, -1)), min(lo), max(hi), max(values(hi, 1))])


def aggregate(profiles):
    """Equal pass weight. Retain distinct common and per-pass shift uncertainty sets."""
    if (tuple(p.day for p in profiles) != DAYS or
            any(not np.array_equal(p.shift, profiles[0].shift) or
                p.kappa != profiles[0].kappa for p in profiles)):
        raise ValueError("need three ordered passes and compatible hypotheses")
    kappa = profiles[0].kappa

    def data(p):
        return p.obs, p.unit*kappa, p.quad, p.padding

    groups = [data(p) for p in profiles]
    common = bounds(*(np.mean(v, axis=0) for v in zip(*groups, strict=True)))
    free = np.mean([bounds(*v) for v in groups], axis=0)
    nominal = np.mean([p.stats["gap_m2"] for p in profiles])
    unit = np.mean([p.stats["unit_support"] for p in profiles])
    return dict(nominal_m2=nominal, kappa_to_tie_zero_shift=abs(nominal)/unit if unit > 1e-13 else None,
                zero_shift_m2=[nominal-kappa*unit, nominal+kappa*unit],
                common_m2=common, independent_m2=free,
                conditional_result="A" if free[0] > 0. else ("B" if free[-1] < 0. else "undecided"),
                per_pass={p.day: p.stats for p in profiles})
