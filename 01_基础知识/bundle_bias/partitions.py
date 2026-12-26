"""Integer backend for weighted piecewise-linear functions of channel differences."""
from itertools import combinations

import numpy as np


class Piece:
    """Sum w*(|b-z|-|a-z|), with integer residuals and mass."""
    def __init__(self, terms=()):
        jumps = {}
        offset = 0
        for a, b, w in terms:
            offset += w*(b-a)
            jumps[a] = jumps.get(a, 0)-2*w
            jumps[b] = jumps.get(b, 0)+2*w
        slope, intercept, knots = [0], [offset], []
        for x, jump in sorted(jumps.items()):
            if jump:
                knots.append(x)
                slope.append(slope[-1]+jump)
                intercept.append(intercept[-1]-x*jump)
        self.x, self.m, self.c = [np.array(v, np.int64) for v in (knots, slope, intercept)]

    def __call__(self, z):
        k = np.searchsorted(self.x, z)
        return self.m[k]*z+self.c[k]

    def inside(self, u):
        return self.x[abs(self.x) < 2*u]


def _pieces(terms):
    groups = {}
    for i, j, a, b, w in terms:
        if i != j:
            groups.setdefault((i, j), []).append((a, b, w))
            groups.setdefault((j, i), []).append((-a, -b, w))
    return {key: Piece(rows) for key, rows in groups.items()}


def _leaf(f, g, t, s, d, u):
    """For a batch of core values t,s, find the extrema over one independent leaf.

    In each row d=s-t is fixed. Its values are indexed by row, not column.
    """
    lo = f(-u-t)+g(-u-s)
    hi = f(u-t)+g(u-s)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    for a, b, base, diff in ((f, g, t, d), (g, f, s, -d)):
        knots = a.inside(u)
        for direction in (-1, 1):
            # For a nonnegative directed knot distance r, the moving candidate
            # base + direction*r is legal iff r <= u - direction*base.
            x = knots[knots >= 0] if direction > 0 else knots[knots < 0][::-1]
            if not x.size:
                continue
            count = np.searchsorted(direction*x, u-direction*base, side="right")
            values = a(x)[None, :]+b(x[None, :]-diff)
            row = np.arange(len(values))[:, None]
            idx = np.maximum(count-1, 0)
            np.minimum(lo, np.minimum.accumulate(values, axis=1)[row, idx], out=lo, where=count > 0)
            np.maximum(hi, np.maximum.accumulate(values, axis=1)[row, idx], out=hi, where=count > 0)
    return lo, hi


def _book(nodes, pieces, hubs, u, limit):
    """Enumerate core projections of arrangement vertices with a two-node cover."""
    i, j = hubs
    zero = Piece()
    core = pieces.get((i, j), zero)
    leaves = {k: (pieces.get((i, k), zero), pieces.get((j, k), zero))
              for k in nodes if k not in hubs}
    tx, sy = {-u, u}, {-u, u}
    diagonals = set(map(int, core.inside(u)))
    for f, g in leaves.values():
        a, b = f.inside(u), g.inside(u)
        for support, z in ((tx, a), (sy, b)):
            for v in map(int, z):
                support.add((u if v >= 0 else -u)-v)
        if len(a)*len(b) > limit:
            raise OverflowError("crossing count exceeds budget")
        for v in map(int, a):
            diagonals.update(v-w for w in map(int, b) if abs(v-w) <= 2*u)
    x, y, diag = (np.array(sorted(z), np.int64) for z in (tx, sy, diagonals))
    if len(x)*len(y)+(len(x)+len(y))*len(diag) > limit:
        raise OverflowError("core arrangement too large; no partial guarantee")
    best, worst, queries = None, None, 0

    def examine(t, s, d):
        nonlocal best, worst, queries
        valid = (abs(t) <= u) & (abs(s) <= u)
        queries += int(np.count_nonzero(valid))
        # Discard infeasible columns after summation; they cannot win either direction.
        lo = np.broadcast_to(core(d), t.shape).copy()
        hi = lo.copy()
        for f, g in leaves.values():
            a, b = _leaf(f, g, t, s, d, u)
            lo += a
            hi += b
        lo[~valid], hi[~valid] = 2**62, -(2**62)
        for arr, low in ((lo, True), (hi, False)):
            idx = int(np.argmin(arr) if low else np.argmax(arr))
            if valid.flat[idx]:
                value = (int(arr.flat[idx]), int(t.flat[idx]), int(s.flat[idx]))
                if low and (best is None or value < best):
                    best = value
                if not low and (worst is None or value > worst):
                    worst = value

    # First family: both core variables pinned directly or through one leaf.
    t, s = np.repeat(x, len(y))[:, None], np.tile(y, len(x))[:, None]
    for a in range(0, len(t), 1024):
        b = a+1024
        examine(t[a:b], s[a:b], s[a:b]-t[a:b])
    # Second family: a core difference is pinned. At least one core value is pinned.
    for a in range(0, len(diag), 256):
        d = diag[a:a+256, None]
        t = np.concatenate((np.broadcast_to(x, (len(d), len(x))), y[None, :]-d), axis=1)
        examine(t, t+d, d)

    def witness(record, low):
        target, t, s = record
        z = {i: t, j: s}
        score = int(core(s-t))
        for k, (f, g) in leaves.items():
            choices = np.r_[-u, u, t+f.inside(u), s+g.inside(u)]
            choices = choices[abs(choices) <= u]
            values = f(choices-t)+g(choices-s)
            a = int(np.argmin(values) if low else np.argmax(values))
            z[k] = int(choices[a])
            score += int(values[a])
        if score != target:
            raise ArithmeticError("chosen leaf assignments do not attain the envelope")
        return target, z

    return witness(best, True), witness(worst, False), queries


def _forest(nodes, pieces, u, limit):
    """Generic small-graph fallback: extend all rooted tight-edge forests."""
    seen, pending = set(), [dict()]
    low = high = None
    queries = 0
    while pending:
        z = pending.pop()
        key = tuple(z.get(i) for i in nodes)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > limit:
            raise OverflowError("forest size exceeds budget; no partial guarantee")
        if len(z) == len(nodes):
            queries += 1
            score = sum(int(f(z[j]-z[i])) for (i, j), f in pieces.items() if i < j)
            if low is None or score < low[0]:
                low = score, z
            if high is None or score > high[0]:
                high = score, z
            continue
        for i in nodes:
            if i in z:
                continue
            test = {-u, u}
            for j, t in z.items():
                if (j, i) in pieces:
                    test.update(int(x) for x in pieces[j, i].inside(u)+t if abs(x) <= u)
            for value in test:
                pending.append({**z, i: value})
    return low, high, queries


def solve(terms, u, *, limit=5_000_000, force_forest=False):
    """terms contain (channel_i,channel_j,residual_A,residual_B,integer_mass)."""
    if not terms or u < 0:
        raise ValueError("empty terms or negative bound")
    nodes = tuple(sorted({v for row in terms for v in row[:2]}))
    if len(nodes) > 5:
        raise ValueError("at most five channels")
    # Bound both the slope times provisional arguments and the intercept sums.
    r = max(max(abs(a), abs(b)) for _, _, a, b, _ in terms)
    mass = sum(w for *_, w in terms)
    if 64*(r+4*u+1)*max(mass, 1) >= 2**62:
        raise OverflowError("unverified int64 range; coarsen certified tick or reduce integer units")
    constant = sum(w*(abs(b)-abs(a)) for i, j, a, b, w in terms if i == j)
    pieces = _pieces(terms)
    if not pieces or u == 0:
        val = sum(w*(abs(b)-abs(a)) for _, _, a, b, w in terms)
        z = {i: 0 for i in nodes}
        return (val, z), (val, z.copy()), 1
    active = sorted({v for pair in pieces for v in pair})
    covers = [(i, j) for i, j in combinations(active, 2)
              if all(i in pair or j in pair for pair in pieces)]
    if force_forest or not covers:
        low, high, visits = _forest(nodes, pieces, u, min(limit, 300000))
    elif len(active) == 2:
        i, j = active
        f = pieces[i, j]
        x = np.r_[-2*u, 2*u, f.inside(u)]
        scores = f(x)

        def pick(k):
            d = int(x[k])
            t = -u if d >= 0 else u
            return int(scores[k]), {v: t if v == i else t+d if v == j else 0 for v in nodes}

        low, high, visits = pick(np.argmin(scores)), pick(np.argmax(scores)), len(x)
    else:
        hubs = max(covers, key=lambda pair: len(pieces[pair].x) if pair in pieces else 0)
        low, high, visits = _book(nodes, pieces, hubs, u, limit)
    return (low[0]+constant, low[1]), (high[0]+constant, high[1]), visits
