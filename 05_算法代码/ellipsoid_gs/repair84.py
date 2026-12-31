"""R404. Revisit sparse anchors with two rectified linear grayscale images.

matcher(left,right,no_anchors,f,B,cx,cy) returns disparity, acceptance and
confidence. It must operate on its arguments alone. See R398/classical.py.
"""
from dataclasses import dataclass

import numpy as np

if __package__:
    from . import gap82 as gs
else:
    import gap82 as gs


@dataclass
class Choice:
    proposal: np.ndarray
    take: np.ndarray
    color_only: bool = False


def _match(p, matcher, rows):
    """No value or derivative of old enters the naked stereo pass."""
    left, right = p.left[rows].copy(), p.right[rows].copy()
    blank = np.full_like(left, np.nan, dtype=float)
    # Horizontal matching only. cy is unused by this matcher.
    d, ok, conf = matcher(left, right, blank, p.f, p.B, p.cx, p.cy)
    if (any(a.shape != left.shape for a in (d, ok, conf)) or
            not np.isfinite(d).all() or not np.isfinite(conf).all()
            or np.any((d < 2) | (d > 18)) or ok.dtype != bool):
        raise ValueError("matcher contract")
    return d, ok


def proposals(p, matcher):
    """Even rows predict odd ones and vice versa. No vertical interpolation of images."""
    p.validate()
    full, reliable = _match(p, matcher, slice(None))
    raw = np.empty_like(full)
    valid = np.empty_like(reliable)
    for parity in (0, 1):
        rows = slice(parity, None, 2)
        raw[rows], valid[rows] = _match(p, matcher, rows)
    cross = np.empty_like(full)
    good = np.zeros_like(reliable)
    cross[1:-1] = (raw[2:]+raw[:-2])*.5
    good[1:-1] = valid[2:] & valid[:-2] & (abs(raw[2:]-raw[:-2]) <= .48)
    cross[[0, -1]] = raw[[1, -2]]
    return (full, reliable), (cross, good)


def _profiles(p, y, x, candidates):
    """N x K disparities. Exact profile over per-sample shared gray, row offset and 3 slopes."""
    dx = np.arange(-4, 5)
    weight = np.array([1, 1, 2, 3, 6, 3, 2, 1, 1], dtype=float)
    weight /= weight.sum()
    left_x = x[:, None]+dx
    left = p.left[y[:, None], left_x]
    w = p.left.shape[1]
    best = np.full_like(candidates, np.inf, dtype=float)
    for slope in (-.12, 0., .12):
        u = left_x[:, None, :] - (candidates[..., None]+slope*dx)
        supported = ((u >= 0) & (u <= w-1)).all(axis=-1)
        i = np.clip(np.floor(u).astype(int), 0, w-2)
        t = u - i
        rows = y[:, None, None]
        right = (1.-t)*p.right[rows, i]+t*p.right[rows, i+1]
        residual = right-left[:, None, :]
        offset = np.clip((weight*residual).sum(axis=-1), -.06, .06)
        # Twice the profiled joint squared loss. Shifted latent gray unconstrained.
        value = (weight*(residual-offset[..., None])**2).sum(axis=-1)
        best = np.minimum(best, np.where(supported, value, np.inf))
    mean = (weight*left).sum(axis=-1)
    texture = np.sqrt((weight*(left-mean[:, None])**2).sum(axis=-1))
    return np.sqrt(best), texture


def _gates(p, d, quality):
    w = d.shape[1]
    col = np.arange(w)[None, :]
    ready = p.known & quality & (abs(d-p.old) >= .6) & (col >= 4) & (col < w-4)
    by_gain = np.zeros_like(ready)
    exclusive = np.zeros_like(ready)
    yy, xx = np.nonzero(ready)
    grid = np.arange(2., 18.01, .5)
    for i in range(0, len(xx), 256):
        y, x = yy[i:i+256], xx[i:i+256]
        alt = d[y, x]
        table = np.column_stack((p.old[y, x], alt, np.broadcast_to(grid, (len(x), len(grid)))))
        error, tex = _profiles(p, y, x, table)
        old, new = error[:, 0], error[:, 1]
        rival = np.where(abs(grid-alt[:, None]) >= 1., error[:, 2:], np.inf).min(axis=1)
        supported = (np.isfinite(old) & np.isfinite(rival) & (tex >= .023) & (new <= .045)
                     & (new+.018 <= old) & (new <= .70*old))
        by_gain[y, x] = supported
        exclusive[y, x] = supported & (new+.008 <= rival)
    return ready, by_gain, exclusive


def decide(p, matcher):
    """Arm names are fixed. Each proposal is a disparity field, not an extra vote."""
    (full, valid), (cross, good) = proposals(p, matcher)
    ready, gain, main = _gates(p, cross, good)
    _, _, reused = _gates(p, full, valid)
    none = np.zeros_like(p.known)
    choices = dict(keep=Choice(full, none), paint=Choice(full, none, True),
                   direct=Choice(full, p.known), confident=Choice(full, p.known & valid),
                   simple=Choice(full, p.known & valid & (abs(full-p.old) >= .6)),
                   cross=Choice(cross, p.known), screened=Choice(cross, ready),
                   no_rival=Choice(cross, gain), reuse=Choice(full, reused),
                   main=Choice(cross, main))
    return choices, full


def materialize(p, choice, context=None):
    """One serialized field per action. Optional dense stress test freezes non-anchor kernels."""
    p.validate()
    old, take, prop = p.old, choice.take, choice.proposal
    if (take.shape != old.shape or take.dtype != bool or prop.shape != old.shape or
            (take & ~p.known).any() or not np.isfinite(prop).all() or
            np.any((prop < 2) | (prop > 18))):
        raise ValueError("invalid repair")
    if not p.known.any() and context is None:
        return None
    d = np.where(take, prop, old)
    # Use only proposals of the same parity for vertical slopes.
    slope = np.zeros((*old.shape, 2), dtype=float)
    for parity in (0, 1):
        slope[parity::2] = gs._flat_gradient(prop[parity::2])
    slope[..., 1] *= .5
    slope[~take] = 0.
    if context is not None:
        if context.shape != old.shape or not np.isfinite(context).all():
            raise ValueError("invalid frozen context")
        d = np.where(p.known, d, context)
        slope = np.where(p.known[..., None], slope, gs._flat_gradient(context))
    # Shape is a lift of local disparities with fixed conditional width, never a thickness fit.
    radii = np.full((*old.shape, 2), .285 if context is None else .52)
    state = gs.lift(p, d, slope, radii, np.full_like(d, .04))
    y, x = np.nonzero(np.isfinite(d))
    u = x-d[y, x]
    allow = (p.known if choice.color_only else take)[y, x] & (u >= 0)
    k = np.clip(np.floor(u).astype(int), 0, old.shape[1]-2)
    right = p.right[y, k]*(1-(u-k)) + p.right[y, k+1]*(u-k)
    state["gray"][allow] = ((p.left[y, x]+right)*.5)[allow]
    return state


def repair(left, right, old, f, B, cx, cy, matcher):
    """Return the reloaded sparse field and replacement mask. Preserve holes."""
    p = gs.Pair(left, right, old, f, B, cx, cy)
    choices, _ = decide(p, matcher)
    chosen = choices["main"]
    return gs.reload_field(gs.dump(materialize(p, chosen))), chosen.take.copy()


def _continuous_min(p, y, x, d):
    """Minimum far-rival RMS over continuous disparity at each of three fixed slopes."""
    dx = np.arange(-4, 5)
    weight = np.array([1, 1, 2, 3, 6, 3, 2, 1, 1], dtype=float)/20.
    answer = np.full(len(x), np.inf)
    width = p.left.shape[1]

    def mean(a):
        return (a*weight).sum(axis=-1)

    for s in (-.12, 0., .12):
        knots = np.unique(np.round((np.arange(1, 20)[:, None]-s*dx).ravel(), 8))
        knots = knots[(knots >= 2) & (knots <= 18)]
        u = x[:, None, None] + (1.-s)*dx
        start = np.maximum(knots[:-1], x[:, None]+4*(1.-s)-(width-1))
        stop = np.minimum(knots[1:], x[:, None]-4*(1.-s))
        for low, high in ((start, np.minimum(stop, d[:, None]-1.)),
                          (np.maximum(start, d[:, None]+1.), stop)):
            valid = low <= high
            hi = np.maximum(low, high)
            # R(u-t) - L = a + b*t locally, t measured from low.
            j = np.clip(np.floor(u-(low+hi)[..., None]/2.).astype(int), 0, width-2)
            right = p.right[y[:, None, None], j]
            b = right-p.right[y[:, None, None], j+1]
            a = (right-b*(u-low[..., None]-j)
                 - p.left[y[:, None, None], x[:, None, None]+dx])
            ma, mb, ab, bb = mean(a), mean(b), mean(a*b), mean(b*b)
            # Interior stationary point, two boundaries of the offset and two of disparity.
            for step in (np.zeros_like(low), hi-low,
                         (ma*mb-ab)/np.maximum(bb-mb**2, 1.e-20),
                         (.06*mb-ab)/np.maximum(bb, 1.e-20),
                         (-.06*mb-ab)/np.maximum(bb, 1.e-20)):
                t = np.clip(step, 0., hi-low)
                z = a+b*t[..., None]
                rms = np.sqrt(mean((z-np.clip(mean(z), -.06, .06)[..., None])**2))
                answer = np.minimum(answer, np.where(valid, rms, np.inf).min(axis=1))
    return answer


def continuous(p, choice):
    """Supplemental veto. Same held-out scanline as the main arm."""
    take = choice.take.copy()
    y, x = np.nonzero(take)
    for j in range(0, len(y), 96):
        yy, xx = y[j:j+96], x[j:j+96]
        d = choice.proposal[yy, xx]
        score = _profiles(p, yy, xx, d[:, None])[0][:, 0]
        take[yy, xx] = score+.008 <= _continuous_min(p, yy, xx, d)
    return Choice(choice.proposal, take)
