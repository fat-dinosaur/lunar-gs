"""Independent soft closure and one-fold action, exact units of 1/256 metre."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

T = 256
N = 33
P = N*N
Y, X = np.indices((N, N)).reshape(2, -1)
YX = np.arange(P).reshape(N, N)
I = np.repeat(YX[:, 16], 6)
J = YX[:, [12, 20, 8, 24, 4, 28]].ravel()
U, V = YX[:, :-1].ravel(), YX[:, 1:].ravel()
CENTERS = list(product(range(14, 19), repeat=2))


def check(ok, msg):
    if not np.all(ok):
        raise ValueError(msg)


def diff(v):
    return v[J]-v[I]


@lru_cache(None)
def disc(x, y):
    return np.flatnonzero((X-x)**2+(Y-y)**2 <= 4)


@lru_cache(None)
def support(x, y):
    outer = np.maximum(abs(X-x), abs(Y-y))
    local = YX[y-13:y+14, x-13:x+14].ravel()
    return outer >= 13, local


@lru_cache(None)
def graph():
    # Independent directed inequalities. Merge parallel edges by minimum.
    edges = {}
    for y, x in product(range(-13, 14), repeat=2):
        i = 27*(y+13)+x+13
        r = max(abs(x), abs(y))
        def put(a, b, w):
            if max(abs(a), abs(b)) <= 13:
                j = 27*(b+13)+a+13
                edges[i, j] = min(w, edges.get((i, j), w))
        for d in (-1, 1):
            put(x+d, y, 16 if x*d >= 0 else 56)
            put(x, y+d, 16 if y*d >= 0 else 56)
        for a, b in product((-1, 1), repeat=2):
            tol = 4*max(8, min(24, 36-4*r))
            put(a*x, b*y, tol)
            put(a*y, b*x, tol)
    row, col = np.array(list(edges)).T
    w = np.array(list(edges.values()))
    adj = csr_matrix((w, (row, col)), shape=(729, 729))
    d = dijkstra(adj, directed=True)
    check(np.isfinite(d) & (d == np.floor(d)) & (d < 4096), "distance budget")
    return d.astype(np.int32), row, col, w


def close(lo, hi, local):
    # An edge i->j with weight w represents f[j] <= f[i]+w.
    d = graph()[0]
    a, c = lo.copy(), hi.copy()
    a[local] = (lo[local][None, :]-d).max(axis=1)
    c[local] = (hi[local][:, None]+d).min(axis=0)
    return a, c


def skip_gaps(a, c, gaps, local):
    """Least and greatest feasible fields for unary interval unions plus differences."""
    if not gaps:
        return a, c
    pos = np.full(P, -1, dtype=int)
    pos[local] = np.arange(len(local))
    d = graph()[0]
    while True:
        altered = False
        for k, lo, hi in gaps:
            if lo < a[k] < hi:
                if pos[k] < 0 or hi > c[k]:
                    return None
                a[local] = np.maximum(a[local], hi-d[:, pos[k]])
                altered = True
            if lo < c[k] < hi:
                if pos[k] < 0 or lo < a[k]:
                    return None
                c[local] = np.minimum(c[local], lo+d[pos[k]])
                altered = True
        if np.any(a > c):
            return None
        if not altered:
            return a, c


@dataclass
class Branch:
    s: int
    x: int
    y: int
    a: np.ndarray
    c: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @property
    def key(self):
        return self.s, self.x, self.y

    @property
    def inner(self):
        return disc(self.x, self.y)

    def cap(self):
        return int(self.c[self.inner].sum())


def member(f, x, y, lo, hi):
    outside, local = support(x, y)
    _, i, j, w = graph()
    return (not np.any(f[outside]) and f.min() >= 0 and
            np.all((lo <= f) & (f <= hi)) and np.all(f[local[j]]-f[local[i]] <= w))


def make(s, x, y, a, c, other=None):
    low = a[J]-c[I]
    high = c[J]-a[I]
    if other is not None:
        l, h = other
        low = np.maximum(low, l[J]-h[I])
        high = np.minimum(high, h[J]-l[I])
    check(low <= high, "inconsistent readout")
    return Branch(s, x, y, a, c, low, high)


def orient(s, lo, hi):
    return (lo, hi) if s == 1 else (-hi, -lo)


def hulls(lo, hi, gaps):
    simple, union = [], []
    for s in (-1, 1):
        l, h = orient(s, lo, hi)
        if h.min() < 0:
            continue
        holes = [(k, *orient(s, p, q)) for k, p, q in gaps]
        for x, y in CENTERS:
            outside, local = support(x, y)
            if np.any(l[outside] > 0):
                continue
            a, c = close(np.maximum(0, l), np.where(outside, 0, h), local)
            if np.any(a > c):
                continue
            check(member(a, x, y, l, h) and member(c, x, y, l, h), "box witness")
            simple.append(make(s, x, y, a, c))
            sol = skip_gaps(a.copy(), c.copy(), holes, local)
            if sol is not None:
                aa, cc = sol
                check(member(aa, x, y, l, h) and member(cc, x, y, l, h)
                      and not any(p < aa[k] < q or p < cc[k] < q for k, p, q in holes),
                      "union witness")
                union.append(make(s, x, y, aa, cc))
    check(simple and union, "empty scene")
    return simple, union


def coupled(branches, lo, hi, delta=(-32, 32)):
    """Lift one common displacement into all nodal bounds, solve by interval elimination."""
    out = []
    for b in branches:
        s = b.s
        l, h = orient(s, lo, hi)
        a, c = close(l, h, support(b.x, b.y)[1])
        if (a > c).any():
            continue
        left, right = orient(-s, *delta)
        left = max(left, int((b.a-c).max()))
        right = min(right, int((b.c-a).min()))
        if left > right:
            continue
        # Convexify any surviving holes after this intersection. Still conservative.
        aa = np.maximum(b.a, a+left)
        cc = np.minimum(b.c, c+right)
        check((aa <= cc).all() and member(aa, b.x, b.y, b.a, b.c)
              and member(cc, b.x, b.y, b.a, b.c), "shared shift closure")
        out.append(make(s, b.x, b.y, aa, cc, (a, c)))
    return out


def movement(z, branches, protect=True):
    """Upper envelope of the feasible action lattice for a single anonymous input."""
    check(len(branches) > 0, "no live branch")
    s = branches[0].s
    if any(b.s != s for b in branches):
        return np.zeros(P, dtype=np.int32)
    top = np.minimum.reduce([b.a for b in branches])
    dz = s*(z[V]-z[U])
    source = np.full(P, P)
    edges = [(source, np.arange(P), top), (U, V, T//4-dz), (V, U, T//4+dz)]
    if protect:
        pos = np.maximum(0, np.minimum.reduce([b.low for b in branches]))
        neg = np.maximum(0, -np.maximum.reduce([b.high for b in branches]))
        edges.extend([(I, J, pos), (J, I, neg)])
    i, j, w = [np.concatenate(items) for items in zip(*edges)]
    adj = csr_matrix((w, (i, j)), shape=(P+1, P+1))
    check(adj.nnz == len(w) and min(w) >= 0, "duplicate or negative edge")
    d = dijkstra(adj, directed=True, indices=P)
    check(np.isfinite(d) & (d == np.floor(d)), "action distance")
    check(d[j]-d[i] <= w, "action constraint")
    u = d[:P].astype(np.int32)
    check(np.abs(z+s*u) <= 4*T, "height cap")
    return s*u


def worst(v, branches):
    scores = []
    for b in branches:
        n, m = b.s*int(v[b.inner].sum()), b.cap()
        check(0 <= n <= m, "fraction")
        if m:
            scores.append((Fraction(n, m), b.key, b))
    check(len(scores), "no positive branch")
    return min(scores, key=lambda row: row[:2])
