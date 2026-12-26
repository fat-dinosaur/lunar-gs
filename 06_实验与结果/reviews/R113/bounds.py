"""R113 scalar bounds. Inputs are in orthonormal coordinates of the image of F.
Analytic examples only. Ordinary binary64, no directed rounding.
"""
from dataclasses import dataclass
from math import fsum, isfinite, log, sqrt
from statistics import NormalDist


@dataclass(frozen=True)
class Energy:
    q: float        # squared norm of Fy
    nlo: float      # lower noise energy
    nhi: float      # upper noise energy
    h: float        # upper absolute noise along true unit direction
    lo: float       # lower A
    hi: float       # upper A


def energy(q, spectra, delta_n, delta_x):
    """spectra = [(trace, trace_of_square, max_eigenvalue)] for one or two endpoints."""
    if len(spectra) not in (1, 2) or not (0 < delta_n and 0 < delta_x and delta_n+delta_x < 1):
        raise ValueError("endpoint count or failure budgets")
    if not isfinite(q) or q < 0:
        raise ValueError("observation energy")
    lower, upper, op = [], [], []
    rate = log(2/delta_n)
    for tau, v2, lam in spectra:
        if not all(isfinite(x) and x >= 0. for x in (tau, v2, lam)):
            raise ValueError("invalid spectrum")
        span = 2*sqrt(v2*rate)
        lower.append(tau-span)
        upper.append(tau+span+2*lam*rate)
        op.append(lam)
    nlo, nhi = max(0., min(lower)), max(upper)
    h = -NormalDist().inv_cdf(delta_x/2)*sqrt(max(op))
    limit = h*h + q - nlo
    if limit < 0:
        return None
    lo = max(0., sqrt(h*h+max(0., q-nhi))-h, h-sqrt(limit), sqrt(q)-sqrt(nhi))
    hi = min(h+sqrt(limit), sqrt(q)+sqrt(nhi))
    if lo > hi:
        return None
    return Energy(q,nlo,nhi,h,lo,hi)


def anchor_range(e, terms=(), remainder_center=0., remainder_norm=0.):
    """terms=(weight, lower, upper) for simultaneously covered anchor products.
    Remainder center = <v,r>, remainder norm = ||r||. Exact decomposition required.
    """
    if remainder_norm < 0:
        raise ValueError("remainder norm")
    span = sqrt(e.nhi)*remainder_norm
    lows, highs = [remainder_center, -span], [remainder_center, span]
    for w, l, h in terms:
        if h < l:
            raise ValueError("anchor order")
        lows.append(min(w*l, w*h))
        highs.append(max(w*l, w*h))
    return fsum(lows), fsum(highs)


def extrema(e, a, b, c):
    """Range of a*A + b/A + c over the certified interval for A."""
    pts = [e.lo,e.hi]
    if a and b/a > 0:
        t = sqrt(b/a)
        if e.lo < t < e.hi:
            pts.append(t)
    vals = [a*t+b/t+c for t in pts]
    return min(vals), max(vals)


def projection(e, c, interval, gap=False):
    """Return range of <u/A,g> or A-<u/A,g> for g=c*v+other.
    interval must simultaneously enclose <u,other>. None means abstain.
    """
    if e is None or e.lo <= 0:
        return None
    lo, hi = interval
    if not all(isfinite(z) for z in (c,lo,hi)) or lo > hi:
        raise ValueError("invalid interval")
    offset = float(gap)
    if gap:
        c, lo, hi = -c, -hi, -lo
    # First interval uses the noise along the (fixed, unknown) truth.
    l0 = extrema(e, offset+c, lo, -abs(c)*e.h)[0]
    h0 = extrema(e, offset+c, hi, abs(c)*e.h)[1]
    # Second interval uses the total noise energy; intersect on the same event.
    tmp = [c*(e.q-z)*.5 for z in (e.nlo,e.nhi)]
    l1 = extrema(e, offset+c/2, lo+min(tmp), 0.)[0]
    h1 = extrema(e, offset+c/2, hi+max(tmp), 0.)[1]
    if max(l0,l1) > min(h0,h1):
        return None
    return max(l0,l1), min(h0,h1)


def gain(change, midpoint_gap):
    """Bounds for true amplitude loss decrease. Positive lower end certifies."""
    if change is None or midpoint_gap is None:
        return None
    values = [2*s*t for s in change for t in midpoint_gap]
    return min(values), max(values)
