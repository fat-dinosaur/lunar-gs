"""R409. Single-pixel axial depth envelopes, not a simultaneous shape solver.

Dense integer left-view centres, alpha=.96, filter=.30, cutoff q<=9.
The uncertainty budget concerns *projected centre coordinates*, not Z.
See reviews/R409/PROOF.md for the real-arithmetic theorem and LOCK.md for pads.
"""
from decimal import Decimal, localcontext
from functools import lru_cache
import numpy as np

PEAK = .96
K = 8
PAD = 1.e-7        # metres, includes compression at depth range <=120 m
SHIFT = "0.0000001"


def ordered(z, low, high):
    """Sharp closed hull for sorted depths and independent closed opacity boxes.

    Each column is a ray. Preconditions: finite sorted z, positive minimum
    coverage, 0 <= low <= high <= 1. Does not include numeric guard bands.
    Use binary64 inputs. Nonrepresentable intermediate arithmetic can raise
    FloatingPointError, including underflow outside the safe depth regime.
    """
    z, low, high = [np.asarray(x, dtype=np.float64) for x in (z, low, high)]
    if (z.ndim != 2 or z.shape != low.shape or z.shape != high.shape or not z.size
            or not all(np.isfinite(x).all() for x in (z, low, high))
            or (z[1:] < z[:-1]).any() or (low < 0).any() or (low > high).any()
            or (high > 1).any() or not (low.max(axis=0) > 0).all()):
        raise ValueError("invalid depth order, opacity or coverage")

    # A single strong layer bounds coverage away from zero for every switch.
    peak = low.max(axis=0)
    small = peak < .125
    accumulate = bool(small.any())

    def extreme(front, back, opt):
        # Prefix sums for all switch points and stable reverse suffix recursion.
        survive = np.empty((len(z)+1, z.shape[1]))
        survive[0] = 1.
        np.cumprod(1-front, axis=0, out=survive[1:])
        prefix = np.empty_like(survive)
        prefix[0] = 0.
        weights = survive[:-1]*front
        np.cumsum(weights*z, axis=0, out=prefix[1:])
        denom = 1-survive[-1]
        if accumulate:
            # Direct hit mass avoids subtracting nearly equal numbers.
            mass = np.empty_like(survive)
            mass[0] = 0.
            np.cumsum(weights, axis=0, out=mass[1:])
            tail = 0.
            denom = np.where(small, mass[-1], denom)
        del weights
        best = prefix[-1]/denom
        value, trans = 0., 1.
        for i in range(len(z)-1, -1, -1):
            a = back[i]
            value = a*z[i]+(1-a)*value
            trans = (1-a)*trans
            denom = 1-survive[i]*trans
            if accumulate:
                tail = a+(1-a)*tail
                denom = np.where(small, mass[i]+survive[i]*tail, denom)
            result = (prefix[i]+survive[i]*value)/denom
            opt(best, result, out=best)
        return best

    # Vanishing transmission tails are harmless for positive, bounded
    # physical depths and non-tiny coverage. Else fail on loss of range.
    safe_tail = peak.min() >= 1e-100 and z.min() >= 1e-50 and z.max() <= 1e50
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise",
                         under="ignore" if safe_tail else "raise"):
            return extreme(high, low, np.minimum), extreme(low, high, np.maximum)
    except FloatingPointError as exc:
        raise FloatingPointError("ordered: float64 range exceeded in ray blend") from exc


@lru_cache(maxsize=128)
def opacity(dx, dy, model, shift=SHIFT):
    """Conservative per-kernel limits at an integer pixel. dx,dy are grid offsets."""
    if model not in ("global", "registered", "unit"):
        raise ValueError("model")
    with localcontext() as ctx:
        ctx.prec = 50
        e = Decimal(shift)
        if not 0 <= e <= Decimal(SHIFT):
            raise ValueError("shift")
        s, a = Decimal(".30"), Decimal(".96")
        b = Decimal(64)/9
        x, y = sorted((Decimal(abs(int(dx))), Decimal(abs(int(dy)))), reverse=True)
        qmax = ((x+e)**2+(y+e)**2)/s
        x, y = max(Decimal(0), x-e), max(Decimal(0), y-e)
        qmin = Decimal(0)
        if model == "registered":
            qmin = (x*x/b if y*b <= (b-s)*x else
                    (x+y)**2/(2*(2*b-s))+(x-y)**2/(2*s))
        elif model == "unit":
            qmin = (x*x+y*y)/(1+s)
        margin = Decimal("1e-12")
        lo = float(a*(-qmax/2).exp()-margin) if qmax <= 9-margin else 0.
        hi = float(a*(-qmin/2).exp()+margin) if qmin <= 9+margin else 0.
        return lo, hi


def _stencil(model):
    radius = {"global": 1, "registered": 8, "unit": 3}[model]
    items = []
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            low, high = opacity(dx, dy, model)
            if high:
                items.append((dy, dx, low, high))
    return items


def _boxes(depth, index, stencil, extra):
    r, c = np.divmod(index, depth.shape[1])
    count = len(stencil)+len(extra)
    z = np.zeros((count, len(index)))
    lo, hi = np.zeros_like(z), np.zeros_like(z)
    for i, (dy, dx, low, high) in enumerate(stencil):
        y, x = r+dy, c+dx
        valid = (y >= 0) & (x >= 0) & (y < depth.shape[0]) & (x < depth.shape[1])
        z[i] = depth.take(y*depth.shape[1]+x, mode="clip")
        lo[i], hi[i] = valid*low, valid*high
    for i, j in enumerate(extra, len(stencil)):
        y, x = divmod(int(j), depth.shape[1])
        valid = (abs(y-r) > 1) | (abs(x-c) > 1)
        z[i] = depth[y, x]
        hi[i] = valid*(PEAK+1e-12)
    order = np.argsort(z.T, axis=1, kind="stable").T
    return [np.ascontiguousarray(np.take_along_axis(a, order, axis=0)) for a in (z, lo, hi)]


def bound(depth, model="global", *, batch=4096):
    """Conservative dense bounds in metres. Also returns the cheap filled upper bound.

    global: unlimited projected shape. registered: post-filter axis marginals
    <= 8/3 px. unit: maximum unfiltered projected standard deviation <=1 px.
    Requires the camera and opacity contract. No border padding or missing cells.
    """
    depth = np.asarray(depth, dtype=np.float64)
    if (depth.ndim != 2 or not depth.size or not np.isfinite(depth).all()
            or depth.min() <= 0 or depth.max() > 120 or batch < 1):
        raise ValueError("expected complete positive physical Z up to 120 m")
    stencil = _stencil(model)
    extra = ()
    if model == "global":
        flat = depth.ravel()
        if len(flat) <= 2*K:
            extra = range(len(flat))
        else:
            ids = np.argpartition(flat, (K-1, len(flat)-K))
            extra = np.r_[ids[:K], ids[-K:]]
    out = np.empty((3, depth.size))
    zmax = depth.max()
    for start in range(0, depth.size, batch):
        idx = np.arange(start, min(start+batch, depth.size))
        z, lo, hi = _boxes(depth, idx, stencil, extra)
        left, right = ordered(z, lo, hi)
        filled = zmax
        for i in range(len(z)-1, -1, -1):
            filled = z[i]*lo[i]+(1-lo[i])*filled
        out[:, idx] = left-PAD, right+PAD, filled+PAD
    return tuple(a.reshape(depth.shape) for a in out)
