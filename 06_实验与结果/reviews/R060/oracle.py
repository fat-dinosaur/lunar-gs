"""R060 independent integer oracle. Unit is 2**-40 m except graph edge lists."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / name) for name in ("01_基础知识", "04_月球数据", "05_算法代码")]
T, U = 1 << 40, 1 << 34
Y, X = np.indices((33, 33), dtype=np.int64)
SIDES = [12, 20, 8, 24, 4, 28]
CENTERS = list(product(range(14, 19), repeat=2))
INDEX = np.arange(729).reshape(27, 27)
Y0, X0 = np.indices(INDEX.shape).reshape(2, -1) - 13
D = np.maximum(abs(X0), abs(Y0))
DISK = X0**2 + Y0**2 <= 4
INF = 1 << 55


def check(cond, reason):
    if not np.all(cond):
        raise AssertionError(reason)


def ticks(a):
    check(np.isfinite(a) & (abs(a) <= 4) & (a*T == np.rint(a*T)), "grid/cap")
    return (a*T).astype(np.int64)


def diff(a):
    return a[:, SIDES] - a[:, 16:17]


def masks(c):
    x, y = c
    inner = (X-x)**2 + (Y-y)**2 <= 4
    ring = np.isin(np.maximum(abs(X-x), abs(Y-y)), (13, 14))
    check((inner.sum(), ring.sum()) == (13, 216), "disk/ring")
    return inner, ring


def arcs(family):
    """Directed rows. Enumerate orbits by grouping on invariant integer pairs."""
    groups = {}
    for i, (x, y) in enumerate(zip(X0.tolist(), Y0.tolist())):
        groups.setdefault(tuple(sorted((abs(x), abs(y)))), []).append(i)
        for j in (i+1, i-1, i+27, i-27):
            if 0 <= j < 729 and abs(x-X0[j])+abs(y-Y0[j]) == 1:
                out = abs(X0[j])+abs(Y0[j]) > abs(x)+abs(y)
                yield i, j, 4 if out else 14, False
    for (_, d), indices in groups.items():
        width = 24 if family == "trend" else max(8, min(24, 36-4*d))
        for i, j in product(indices, repeat=2):
            if i != j:
                yield i, j, width, True


@lru_cache(None)
def graph(family, extra=0):
    """Integer Floyd on raw edges, without the proposed closed form."""
    check(family in ("soft", "trend", "plain"), "graph mode")
    a = np.full((729, 729), 10000, np.int32)
    np.fill_diagonal(a, 0)
    for i, j, w, mirror in arcs(family):
        if mirror and family == "plain":
            continue
        a[i, j] = min(a[i, j], w + (extra if mirror else 0))
    for k in range(len(a)):
        np.minimum(a, a[:, k, None]+a[k, None, :], out=a)
    check((0 <= a) & (a <= 14*52), "disconnected graph")
    return a.astype(np.int64)*U


def orbit_gap(f, c, family="soft"):
    """Return worst signed D4 excess after all *other* shape checks."""
    x, y = c
    r = f[y-13:y+14, x-13:x+14]
    inside = np.maximum(abs(Y-y), abs(X-x)) < 13
    check((f >= 0) & (inside | (f == 0)), "support")
    for b in (r, r.T):
        for a in (b[:, 13:], b[:, 13::-1]):
            step = np.diff(a, axis=1)
            check((-14*U <= step) & (step <= 4*U), "outward slope")
    variants = np.stack([g for k in range(4) for g in
                         (np.rot90(r, k), np.rot90(r, k)[:, ::-1])])
    width = 24 if family == "trend" else np.clip(36-4*D, 8, 24)
    return int((np.ptp(variants, axis=0).ravel()-width*U).max())


def expand(field, c):
    x, y = c
    out = np.zeros_like(X)
    out[y-13:y+14, x-13:x+14] = field.reshape(27, 27)
    return out


@lru_cache(None)
def paired(c):
    x, y = c
    rel = np.where(np.maximum(abs(Y-y), abs(X-x)) < 13, (Y-y+13)*27+X-x+13, 729)
    return rel[:, SIDES], rel[:, 16:17]


def close(lo, hi, dist):
    """Compute paths to and from the zero anchor. Omit redundant anchors."""
    active = lo > 0
    low = np.max(lo[active] - dist[:, active], axis=1, initial=0)
    # The zero boundary guarantees each amplitude <= 14*13.
    active = hi < 182*U
    high = np.min(hi[active, None]+dist[active], axis=0)
    return low, high


@dataclass
class Candidate:
    sign: int
    index: int
    lo: np.ndarray
    hi: np.ndarray
    grid_lo: np.ndarray
    grid_hi: np.ndarray
    gap: int


def candidates(z, a, b, family):
    for s in (-1, 1):
        l, h = (a-z, b-z) if s > 0 else (z-b, z-a)
        if h.min() < 0:
            continue
        for k, (x, y) in enumerate(CENTERS):
            if np.any(l[np.maximum(abs(X-x), abs(Y-y)) >= 13] > 0):
                continue
            lo = np.maximum(l[y+Y0, x+X0], 0)
            hi = np.where(D == 13, 0, h[y+Y0, x+X0])
            p, q = close(lo, hi, graph("plain"))
            if np.any(p > hi):
                continue
            r, t = close(lo, hi, graph(family))
            yield Candidate(s, k, r, t, p, q, max(0, int((r-hi).max())))


@dataclass
class Bounds:
    low: np.ndarray
    high: np.ndarray
    dl: np.ndarray
    dh: np.ndarray
    caps: dict


def union(cases, family, extra=0, compare=None):
    """Add uniform slack (in fine units). Check both attainable surfaces."""
    dist = graph(family)
    if extra:
        dist = np.minimum(graph("plain"), dist+extra)
    # The last node denotes any exterior point. It uses the anchor route.
    dist = np.pad(dist, ((0, 1), (0, 1)), constant_values=INF)
    left, right = X*0+INF, X*0-INF
    dl, dh = left[:, SIDES], right[:, SIDES]
    caps = {}
    for q in cases:
        if q.gap > extra:
            continue
        s, k = key = (q.sign, q.index)
        c = CENTERS[k]
        lo = np.maximum(q.lo-extra, q.grid_lo)
        hi = np.minimum(q.hi+extra, q.grid_hi)
        check(lo <= hi, "threshold")
        if compare is not None:
            a, b = compare[key]
            check((a == lo) & (b == hi), "branch endpoints")
        caps[key] = int(hi[DISK].sum())
        a, b = expand(lo, c), expand(hi, c)
        for f in (a, b):
            check(orbit_gap(f, c, family) <= extra, "extremal feasibility")
        i, j = paired(c)
        # A shortest route either avoids the anchor or visits it once.
        u = -np.minimum(dist[i, j], b[:, 16:17]-a[:, SIDES])
        v = np.minimum(dist[j, i], b[:, SIDES]-a[:, 16:17])
        if s < 0:
            a, b, u, v = -b, -a, -v, -u
        left, right = np.minimum(left, a), np.maximum(right, b)
        dl, dh = np.minimum(dl, u), np.maximum(dh, v)
    if compare is not None:
        check(compare.keys() == caps.keys(), "branch identity")
    if not caps:
        raise ValueError("empty oracle")
    return Bounds(left, right, dl, dh, caps)


def optimum(z, b):
    """Check every row independently, computing both signed extrema by APSP."""
    P = np.full((33, 34, 34), INF, np.int64)
    i = np.arange(34)
    P[:, i, i] = 0
    P[:, 33, :33] = np.minimum(np.maximum(0, b.low), 4*T-z)
    P[:, :33, 33] = np.minimum(np.maximum(0, -b.high), 4*T+z)
    i = np.arange(32)
    P[:, i, i+1] = T//4 - np.diff(z, axis=1)
    P[:, i+1, i] = T//4 + np.diff(z, axis=1)
    P[:, 16, SIDES] = np.maximum(0, b.dl)
    P[:, SIDES, 16] = np.maximum(0, -b.dh)
    for j in range(34):
        np.minimum(P, P[:, :, [j]] + P[:, j:j+1, :], out=P)
    up, dn = P[:, 33, :33], P[:, :33, 33]
    check((up == 0) | (dn == 0), "two-sided action")
    v = up - dn
    w = np.column_stack((v, np.zeros(33, np.int64)))
    check(w[:, None, :] - w[:, :, None] <= P, "joint action")
    return v


def bound(v, caps):
    ratios = []
    for (s, k), cap in caps.items():
        inner, ring = masks(CENTERS[k])
        check(v[ring] == 0, "annulus")
        amount = s*int(v[inner].sum())
        check(0 <= amount <= cap, "amplitude")
        if cap:
            ratios.append(Fraction(amount, cap))
    return min(ratios, default=None)


def compare(z, b, result):
    for name in ("low", "high", "dl", "dh"):
        check(getattr(b, name) == getattr(result.support, name), name)
    check(b.caps == result.support.branches, "denominators")
    check(result.signs == tuple(sorted({s for s, _ in b.caps})), "signs")
    xy = tuple(sorted({CENTERS[k] for _, k in b.caps}))
    check(result.centers_xy == (xy or None), "centers")
    halves = tuple("xy"[j]+label for j in (0, 1) for s, label in
                   ((-1, "<=16"), (1, ">=16"))
                   if xy and all(s*(c[j]-16) >= 0 for c in xy))
    check(result.halves == halves, "halves")
    v = optimum(z, b)
    check(ticks(result.height_m) == z+v, "optimum")
    check(bound(v, b.caps) == result.guaranteed_fraction, "ratio")
    return v


def audit(z, a, b, family):
    """Call target as black box, compare against independent construction."""
    from shape_continuum import estimate, branches
    from shape_evidence import estimate as base
    solve = estimate if family in ("soft", "trend") else base
    result = solve(z/T, a/T, b/T, family=family)
    cases = []
    if solve == estimate:
        cases = list(candidates(z, a, b, family))
        seen = {}
        for block in branches(z, a, b, family):
            for k, lo, hi in zip(block.centers, block.lower, block.upper):
                check((block.sign, int(k)) not in seen, "duplicate center")
                seen[block.sign, int(k)] = lo, hi
        bb = union(cases, family, compare=seen)
        for q in cases:
            if q.gap == 0:
                for f in (q.lo, q.hi):
                    t = z+q.sign*expand(f, CENTERS[q.index])
                    check((a <= t) & (t <= b), "attainability")
    elif family == "box":
        bb = Bounds(a-z, b-z, (a-z)[:, SIDES]-(b-z)[:, 16:17],
                    (b-z)[:, SIDES]-(a-z)[:, 16:17], {})
    else:
        # Comparator only. Its registered template mask is provided by the target.
        r = result.support
        bb = Bounds(r.low, r.high, r.dl, r.dh, r.branches)
    v = compare(z, bb, result)
    return v, bb, cases


def digest(a):
    return sha256(a.astype(a.dtype.newbyteorder("<")).tobytes()).hexdigest()


def exact(v):
    return "" if v is None else str(v)


def grade(v, b, t, c, hard=True):
    """t is the actual signed residual. Compute error changes from scratch."""
    inside, ring = masks(c)

    def center(r):
        return 216*int(r[inside].sum())-13*int(r[ring].sum())

    def improvement(d, w):
        return abs(d)-abs(d-w)

    def sym(u):
        return u[:, 0::2]+u[:, 1::2]

    a, e = improvement(t, v), improvement(diff(t), diff(v))
    other = improvement(sym(diff(t)), sym(diff(v)))
    ratio = Fraction(center(v), center(t))
    cert = bound(v, b.caps)
    if hard:
        check(a == abs(v), "point loss")
        check(e == abs(diff(v)), "contrast loss")
        if b.caps:
            key = (1 if center(t) > 0 else -1, CENTERS.index(c))
            check(key in b.caps, "lost sign or center")
            check(cert is not None and cert <= ratio <= 1, "underperformance")
            check(v[ring] == 0, "ring")
    gain = Fraction(int(a.sum()), 1089*T)
    edges = Fraction(int(e.sum()), 198*T)
    moved = int(np.count_nonzero(v))
    joint = gain >= Fraction(1, 50) and 20*moved >= 1089 and edges >= Fraction(1, 100) and 4*ratio >= 1
    ok = cert is not None and 4*cert >= 1
    return dict(gain_m=str(gain), moved=moved, gain198_m=str(edges), ratio=str(ratio),
                center_gain_m=str(Fraction(abs(center(t))-abs(center(t)-center(v)), 2808*T)),
                worse1089=int((a < 0).sum()), worse198=int((e < 0).sum()),
                worse99=int((other < 0).sum()), cert=exact(cert), supports=len(b.caps),
                actual=int(joint), certified=int(ok) if cert is not None else "",
                both=int(joint and ok) if cert is not None else "")


def worst(v, b):
    def cost(w, l, u):
        x = np.where(w >= 0, l, u)
        return int((abs(x-w)-abs(x)).max(initial=0))
    return cost(v, b.low, b.high), cost(diff(v), b.dl, b.dh)
