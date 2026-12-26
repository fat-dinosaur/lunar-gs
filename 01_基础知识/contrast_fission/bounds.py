"""E025. Small-array reference, ordinary floating point. See KNOWN.md and ROBUST.md."""
from fractions import Fraction
from math import ceil, pi, sqrt, hypot
import numpy as np
from scipy.stats import norm, chi


def array(x, ndim):
    a = np.asarray(x, dtype=float)
    if a.ndim != ndim or not np.isfinite(a).all():
        raise ValueError("non-finite or wrong dimensionality")
    return a


def fission(y, L, z, tau):
    """Synthetic z must be independent of the measurement, and unavailable to training."""
    y, L, z = array(y, 1), array(L, 2), array(z, 1)
    if tau <= 0 or not np.isfinite(tau) or L.shape != (len(y), len(z)):
        raise ValueError("bad fission")
    added = L @ z
    return y + tau*added, y - added/tau


def grid(n):
    """n by n square. Row-major. G is the raw incidence matrix."""
    if n < 2:
        raise ValueError("small grid")
    i, j = np.indices((n, n))
    B = np.column_stack((np.ones(n*n), i.ravel(), j.ravel()))
    eye = np.eye(n*n)
    q, _ = np.linalg.qr(B, mode="reduced")
    P = eye - q @ q.T
    pixels = eye.reshape(n, n, -1)
    G = np.vstack([np.diff(pixels, axis=a).reshape(-1, n*n) for a in (0, 1)])
    return B, G, (P/n, G @ P / sqrt(len(G)))


def prepare(ops, D, L):
    """Return A_m D (list), U (metric, candidate, latent), and H (metric, k, k)."""
    D, L = array(D, 2), array(L, 2)
    if len(ops) < 2 or D.shape[1] < 1 or L.shape[0] != D.shape[0]:
        raise ValueError("expect >=2 protected losses and compatible factors")
    ad = [array(A, 2) @ D for A in ops]
    U = np.stack([x.T @ (A @ L) for A, x in zip(ops, ad)])
    H = np.stack([x.T @ x for x in ad])
    return ad, U, H


def scores(ops, ad, center, base):
    v = array(center, 1) - array(base, 1)
    return np.stack([x.T @ (A @ v) for A, x in zip(ops, ad)])


def normalized(U, signed=False):
    U = array(U, 3)
    rows = U.reshape(U.shape[0]*U.shape[1], U.shape[2])
    lengths = np.linalg.norm(rows, axis=1)
    keep = np.any(rows != 0, axis=1)
    if np.any(lengths[keep] == 0) or not np.isfinite(lengths).all():
        raise ArithmeticError("rescale the factor before normalization")
    W = rows[keep] / lengths[keep, None]
    return np.vstack((W, -W)) if signed else W


def bonf(W, delta=0.05):
    if not 0 < delta < 0.5:
        raise ValueError("tail")
    return float(norm.isf(delta/len(W))) if len(W) else 0.


def order_index(n, delta):
    delta = Fraction(str(delta))
    if n <= 0 or not 0 < delta < Fraction(1, 2):
        raise ValueError("calibration size or tail")
    return ceil((1-delta)*(n+1))


def joint(W, sims, delta=0.05, cap=None):
    """Rank calibration over fresh independent rows, conditional on the training part."""
    W, sims = array(W, 2), array(sims, 2)
    k = order_index(len(sims), delta)
    if W.shape[1] != sims.shape[1] or (cap is not None and not 0 < cap < np.inf):
        raise ValueError("bad joint calibration")
    if not len(W):
        return 0.
    if k > len(sims):
        return np.inf
    values = np.max(sims @ W.T, axis=1)
    if cap is not None:
        values = np.maximum(values, np.linalg.norm(sims, axis=1)/cap)
    return max(0., float(np.partition(values, k-1)[k-1]))


def cap_cost(U, weights, W, cap):
    """Upper support bound for (5). W must include all normalized rows of U."""
    if not 0 < cap < np.inf:
        raise ValueError("bad cap")
    h = weights @ U
    lengths = np.linalg.norm(h, axis=-1)
    # Three feasible dual choices: zero, actual mixture, and best single row.
    cost = np.minimum(cap*lengths, np.linalg.norm(U, axis=-1) @ weights.T)
    if cap > 1 and len(W):
        dots = h @ W.T
        nearest = np.argmax(dots, axis=-1)
        t = np.max(dots, axis=-1)
        R = W[nearest]
        perp = np.linalg.norm(h-t[..., None]*R, axis=-1)
        beta = np.maximum(t-perp/sqrt(cap**2-1), 0.)
        candidate = beta + cap*np.linalg.norm(h-beta[..., None]*R, axis=-1)
        cost = np.minimum(cost, candidate)
    return cost


def radius(U, weights, tau, kind, delta=0.05, sims=None, cap=1.3):
    """Rows of weights must be nonnegative. Outputs an (M, trials) upper penalty."""
    weights = array(weights, 2)
    if np.any(weights < 0) or not 0 < tau < np.inf or not 0 < delta < 0.5:
        raise ValueError("invalid weights, tau or delta")
    W = normalized(U, signed=kind == "two")
    shape = (len(U), len(weights))
    if not len(W):
        return np.zeros(shape)
    s = hypot(1, 1/tau)
    if kind == "ball":
        return s*chi.isf(delta, U.shape[-1])*np.linalg.norm(weights @ U, axis=-1)
    if kind in ("two", "one"):
        c = bonf(W, delta)
    elif kind in ("joint", "cap"):
        c = joint(W, sims, delta, cap if kind == "cap" else None)
    else:
        raise ValueError("unknown certificate")
    if not np.isfinite(c):
        return np.full(shape, np.inf)
    cost = (cap_cost(U, weights, W, cap) if kind == "cap"
            else np.linalg.norm(U, axis=-1) @ weights.T)
    return s*c*cost


def choose(a, H, weights, penalty, guard=1e-11):
    """Strict-improvement variant: reject a trial when any loss is flat.
    Returns (alpha, certified improvements, index). Fails closed on nonfinite cost.
    """
    a, H, weights = array(a, 2), array(H, 3), array(weights, 2)
    if (len(a) < 2 or H.shape != (len(a), a.shape[1], a.shape[1])
            or np.shape(penalty) != (len(a), len(weights))
            or np.any(weights < 0) or np.any(weights.sum(axis=1) > 1+1e-12)
            or not 0 <= guard < np.inf):
        raise ValueError("bad trial")
    S = a @ weights.T - penalty
    G = np.sum((weights @ H)*weights, axis=-1)
    good = np.all((S > guard) & (G > guard) & np.isfinite(S) & np.isfinite(G), axis=0)
    ids = np.flatnonzero(good)
    stop = (np.zeros(a.shape[1]), np.zeros(len(a)), -1)
    if not len(ids):
        return stop
    steps = np.minimum(1., np.min(S[:, ids]/G[:, ids], axis=0))
    lower = (2*S[:, ids]-G[:, ids]*steps)*steps
    j = np.argmax(np.min(lower, axis=0))
    if not (np.isfinite(lower[:, j]).all() and np.min(lower[:, j]) > guard):
        return stop
    return steps[j]*weights[ids[j]], lower[:, j], int(ids[j])


def tail2(c, covered, gaps, parts=2048):
    """(6) lower and upper sums. Gaps are complement lengths, in radians."""
    gaps = array(gaps, 1)
    if (not 0 < c < np.inf or not 0 <= covered <= 2*pi or np.any(gaps < 0)
            or abs(gaps.sum()+covered-2*pi) > 1e-11 or parts < 1):
        raise ValueError("angles, threshold or subdivisions")
    lengths = np.minimum(gaps/2, pi/2)
    x = np.arange(parts+1) / parts
    value = np.exp(-0.5*(c/np.cos(lengths[:, None]*x))**2)
    bulk = covered*np.exp(-c*c/2)/(2*pi)
    return tuple(bulk+lengths @ row.mean(axis=1)/pi
                 for row in (value[:, 1:], value[:, :-1]))


def critical2(covered, gaps, delta=0.05, parts=2048):
    """Two-sided bracket in threshold, without directed floating-point rounding."""
    if not 0 < delta < 0.5:
        raise ValueError("tail")
    roots = []
    for i in (0, 1):
        lo, hi = 0., sqrt(-2*np.log(delta))+1.
        for _ in range(48):
            mid = (lo+hi)/2
            if tail2(mid, covered, gaps, parts)[i] > delta:
                lo = mid
            else:
                hi = mid
        roots.append((lo, hi)[i])
    return tuple(roots)


def robust_bounds(u, z, tau, low, high, c, scalar=False):
    """Min/max bracket for ROBUST (2), centered at y, from a tangent envelope.
    For actual inference subtract the SECOND value, with the intended common c.
    """
    u, z = array(u, 1), array(z, 1)
    if (len(u) != len(z) or not 0 < tau < np.inf or not 0 <= low <= high < np.inf
            or not 0 <= c < np.inf):
        raise ValueError("invalid covariance envelope")
    length = np.linalg.norm(u)
    if not np.any(u):
        return 0., 0.
    if not 0 < length < np.inf:
        raise ArithmeticError("rescale u")
    v = u/length
    z1 = v @ z
    scalar = scalar or len(z) == 1
    z2 = 0. if scalar else np.linalg.norm(z-z1*v)
    if low == high:
        value = length*(low*z1/tau+c*sqrt(low+(low/tau)**2))
        return value, value
    k, d = (low+high)/2, (high-low)/2
    left, right, lower, upper = low, high, -np.inf, np.inf
    for _ in range(55):
        s = (left+right)/2
        if s <= low or s >= high:
            break
        width = sqrt((s-low)*(high-s))
        if scalar:
            rad, slope = sqrt(s+(s/tau)**2), 1+2*s/tau**2
        else:
            rad = sqrt(s+(s*s+width*width)/tau**2)
            slope = 1+(low+high)/tau**2
        linear = c*slope/(2*rad)
        coeff = z1/tau+linear
        upper = min(upper, c*rad-linear*s + k*coeff + d*hypot(coeff, z2/tau))
        lower = max(lower, c*rad+(s*z1+width*z2)/tau)
        if coeff+z2*(k-s)/(width*tau) > 0:
            left = s
        else:
            right = s
    return length*lower, length*max(lower, upper)


def arcs2(U, cone=False, signed=False):
    """Unit directions for a two-column latent factor. Keep metric cones separate."""
    U = array(U, 3)
    if U.shape[-1] != 2:
        raise ValueError("this is a 2-D angular calculation")
    arcs = []
    for group in U:
        rows = group[np.any(group != 0., axis=1)]
        if signed:
            rows = np.vstack((rows, -rows))
        angles = np.arctan2(rows[:, 1], rows[:, 0]) % (2*pi)
        arcs.extend((t, t) for t in angles)
        if not cone:
            continue
        # In the plane every conical combination is generated by at most two rays.
        # Exact binary-float orientation avoids interpreting antipodes as a half-plane.
        rational = [(Fraction(float(x)), Fraction(float(y))) for x, y in rows]
        for i, (x1, y1) in enumerate(rational):
            for j in range(i):
                x2, y2 = rational[j]
                det = x1*y2-y1*x2
                if not det:
                    continue
                a, b = (angles[i], angles[j]) if det > 0 else (angles[j], angles[i])
                if b < a:
                    arcs.extend(((a, 2*pi), (0., b)))
                else:
                    arcs.append((a, b))
    if not arcs:
        raise ValueError("no noisy angular contrast; use radius zero")
    merged = []
    for a, b in sorted(arcs):
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        else:
            merged[-1][1] = max(b, merged[-1][1])
    gaps = [a - s for (_, s), (a, _) in zip(merged, merged[1:])]
    gaps.append(2*pi - merged[-1][1] + merged[0][0])
    covered = max(0., min(2*pi, sum(b-a for a, b in merged)))
    return covered, [v for v in gaps if v > 0]


def robust_penalty(U, weights, z, tau, low, high, delta=0.05, scalar=False, ball=False):
    """Subtract from scores centered on raw y. For nonnegative mixtures only.
    With ball=False, Bonferroni is applied to columns before combining.
    With ball=True, the factor's column count is a conservative joint rank.
    """
    U, weights, z = array(U, 3), array(weights, 2), array(z, 1)
    if (U.shape[1] != weights.shape[1] or U.shape[2] != len(z)
            or np.any(weights < 0) or not 0 < delta < 0.5
            or not 0 <= low <= high < np.inf or not 0 < tau < np.inf):
        raise ValueError("invalid trial or envelope")
    W = normalized(U)
    if not len(W):
        return np.zeros((len(U), len(weights)))
    c = chi.isf(delta, U.shape[-1]) if ball else bonf(W, delta)
    targets = weights @ U if ball else U
    cost = np.array([[robust_bounds(u, z, tau, low, high, c, scalar)[1]
                      for u in block] for block in targets])
    return cost if ball else cost @ weights.T
