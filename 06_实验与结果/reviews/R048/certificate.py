"""Exact checks for the sign-coherent E016 cohort, independent of solver/check."""
import numpy as np
from rebuild import KEYS, need, same

S = 1 << 40
C = 16
J = [12, 20, 8, 24, 4, 28]
JOINT = KEYS[6:]


def ticks(x):
    need(abs(x).max() <= 4, "cap")
    a = (x * S).astype(np.int64)
    same(a, x * S, "lattice")
    return a


def diff(x):
    return x[..., J] - x[..., C, None]


def bounds(z, lo, hi, q):
    a, b = lo-z, hi-z
    lower = np.maximum(q*np.minimum(0, b), -4*S-z)
    upper = np.minimum(q*np.maximum(0, a), 4*S-z)
    left = q*np.minimum(0, b[:, J] - a[:, C, None])
    right = q*np.maximum(0, a[:, J] - b[:, C, None])
    return lower, upper, left, right


def actions(x, z, lo, hi, q, permit_physical_failure=False):
    a, b, l, r = bounds(z, lo, hi, q)
    v = x-z
    if permit_physical_failure:
        a, b = q*np.minimum(hi-z, 0), q*np.maximum(lo-z, 0)
    need(((a <= v) & (v <= b)).all(), "point")
    need(((l <= diff(v)) & (diff(v) <= r)).all(), "contrast")
    if not permit_physical_failure:
        need(abs(np.diff(x)).max() <= S//4, "slope")


def orientation(z, lo, hi):
    # Only the box and plane. A box crossing the plane locks that point.
    positive, negative = np.any(lo > z), np.any(hi < z)
    need(not (positive and negative), "mixed action signs: outside this certificate")
    return -1 if negative else 1


def maximum(z, lo, hi, q, ceiling=None, *, spokes=True):
    """Greatest feasible magnitude for a one-sided scene via monotone relaxation."""
    sign = orientation(z, lo, hi)
    a, b, l, r = bounds(z, lo, hi, q)
    m, plus, minus = (b, r, -l) if sign == 1 else (-a, -l, r)
    if ceiling is not None:
        m = np.minimum(m, ceiling)
    dz = sign*np.diff(z)
    for _ in range(34):
        old = m.copy()
        m[:, 1:] = np.minimum(m[:, 1:], old[:, :-1] + S//4 - dz)
        m[:, :-1] = np.minimum(m[:, :-1], old[:, 1:] + S//4 + dz)
        if spokes:
            m[:, J] = np.minimum(m[:, J], old[:, C, None] + plus)
            m[:, C] = np.minimum(m[:, C], (old[:, J] + minus).min(axis=1))
        if np.array_equal(old, m):
            need(m.min() >= 0, "negative magnitude")
            x = z + sign*m
            if spokes:
                actions(x, z, lo, hi, q)
            else:
                need(abs(np.diff(x)).max() <= S//4, "slope only")
            return x
    raise ValueError("maximum relaxation failed")


def canonical(x, target, z, lo, hi, q):
    """Binary directional derivative DP on each chain conditional on center bit."""
    actions(x, z, lo, hi, q)
    low, high, left, right = bounds(z, lo, hi, q)
    v = x-z
    sign = orientation(z, lo, hi)
    for d in (-1, 1):
        can = v < high if d == 1 else v > low
        slope = d*np.diff(x)
        up = diff(v) == (right if d == 1 else left)
        down = diff(v) == (left if d == 1 else right)
        weight = 34*np.where(d*(target-x) > 0, -1, 1) - int(d == -sign)
        # Infeasible bit patterns incur a larger cost than any 33 unary terms.
        inf = 10000
        off, on = np.zeros_like(v), np.where(can, weight, inf)
        for bit in (0, 1):
            no, yes = off.copy(), on.copy()
            if bit:
                no[..., C] = inf
                no[..., J] += inf*down
            else:
                yes[..., C] = inf
                yes[..., J] += inf*up
            a, b = no[..., 0], yes[..., 0]
            for k in range(1, 33):
                edge = slope[..., k-1]
                a, b = (no[..., k] + np.minimum(a, b + inf*(edge == -S//4)),
                        yes[..., k] + np.minimum(b, a + inf*(edge == S//4)))
            bad = np.argwhere(np.minimum(a, b) < 0)
            need(not len(bad), ("nonoptimal/tie", d, bit, bad[:1]))


def verify(m, t):
    z, lo, hi = (ticks(m[k]) for k in KEYS[:3])
    need(((lo <= t) & (t <= hi)).all() and abs(np.diff(z)).max() <= S//4, "inclusion")
    need(((lo % (S//256) == 0) & (hi % (S//256) == 0)).all(), "box precision")
    need(abs(m["gs"]).max() <= 60, "gs")
    near = np.clip(z, lo, hi)
    same(ticks(m["boundary"]), near, "boundary")
    same(m["guard"], np.clip(m["gs"], np.minimum(near, z)/S, np.maximum(near, z)/S), "guard")
    x = np.stack([ticks(m[k]) for k in JOINT])
    gs = np.rint(m["gs"]*S).astype(np.int64)
    far = z + np.sign(near-z)*(8*S)
    target = np.stack([gs, far, near, (lo+hi)//2, gs, far])
    q = np.array([1, 1, 2, 2, 2, 2])[:, None, None]
    canonical(x, target, z, lo, hi, q)
    need((abs(x-t) <= abs(z-t)).all() and
         (abs(diff(x-t)) <= abs(diff(z-t))).all(), "realized damage")
    same(abs(x[0]-t)-abs(x[1]-t), abs(x[1]-x[0]), "onefold dominance")
    same(x[1], maximum(z, lo, hi, 1), "direct1 ceiling")
    same(x[5], maximum(z, lo, hi, 2), "direct ceiling")
    same(x[5], maximum(z, lo, hi, 2, 2*abs(x[1]-z)), "double and restrict")
    chain = abs(x[[1, 2, 3, 5]]-z)
    need((np.diff(chain, axis=0) >= 0).all(), "ordered non-GS solutions")
    return z, lo, hi, dict(zip(JOINT, x, strict=True))


def controls(z, lo, hi, one):
    v = one-z
    need((v % 1024 == 0).all(), "row multiplier needs exact dyadics")
    p = np.concatenate([z, np.diff(z)], axis=1)
    w = np.concatenate([v, np.diff(v)], axis=1)
    limit = np.full_like(w, S//4)
    limit[:, :33] = 4*S
    caps = np.where(w == 0, 2048, (limit-np.sign(w)*p)*1024 // np.maximum(1, abs(w)))
    k = np.minimum(caps.min(axis=1), 2048)[:, None]
    need(k.min() >= 1024, "row bound")
    steps = dict(raw15=z + v + v//2, raw2=z + 2*v, row=z + k*(v//1024))
    for name, x in steps.items():
        actions(x, z, lo, hi, 2, name != "row")
    return steps, k
