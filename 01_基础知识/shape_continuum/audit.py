"""Independent verifier. Sparse explicit edges, directed Dijkstra with exact small integers."""
from functools import lru_cache
from itertools import product
from math import isqrt
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import dijkstra
from shape_evidence.audit import audit_action

S = 1 << 40
W = S//64
XY = list(product(range(14, 19), repeat=2))
LOCAL = list(product(range(-13, 14), repeat=2))  # y, x
CHOICES = {"patch": ["patch"], "trend": ["trend"], "order": ["order"],
           "bands": ["square", "round"], "core": ["square_core", "round_core"],
           "linear": ["linear"], "soft": ["soft"], "exact": ["exact"]}
COLS = (12, 20, 8, 24, 4, 28)


def require(value, msg):
    if not np.all(value):
        raise AssertionError(msg)


def ix(y, x):
    return 27*(y+13)+x+13


@lru_cache(maxsize=10)
def direct(kind):
    radial = kind in ("order", "square", "round", "square_core", "round_core")
    n = 743 if radial else 729
    edges = {}
    def edge(u, v, cost):
        edges[u, v] = min(edges.get((u, v), 999), cost)
    for i, (y, x) in enumerate(LOCAL):
        m = max(abs(y), abs(x))
        for a, b in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if max(abs(a), abs(b)) <= 13:
                rise = abs(a)+abs(b) > abs(x)+abs(y)
                edge(i, ix(a, b), 4 if rise and kind != "patch" else 14)
        if kind != "patch":
            for a, b in ((x, y), (y, x)):
                for p, q in product((-1, 1), repeat=2):
                    fee = 24
                    if kind == "linear":
                        fee = min(24, 39-3*m)
                    if kind in ("soft", "exact"):
                        fee = min(24, max(8 if kind == "soft" else 0, 36-4*m))
                    edge(i, ix(p*a, q*b), fee)
        if radial:
            r = isqrt(x*x+y*y)
            a = b = min(13, r) if "round" in kind else m
            if kind == "order":
                b = min(13, r+int(r*r < x*x+y*y))
            spread = min(24, max(0, 36-4*m)) if "core" in kind else 24
            edge(i, 729+b, 0)
            edge(729+a, i, spread)
    if radial:
        for j in range(729, 742):
            edge(j, j+1, 0)
            edge(j+1, j, 12)
    start, end = zip(*edges)
    base = csr_matrix((list(edges.values()), (start, end)), shape=(n, n), dtype=np.float64)
    cost = dijkstra(base, directed=True)[:729, :729]
    require(np.isfinite(cost).all() and np.array_equal(cost, cost.astype(int)), "distance")
    return base, cost.astype(np.int64)*W


def warm():
    """Compare all leaf distances independently using plain array indexing."""
    from shape_continuum.kernel import graph, grid_cost, _toll, SUPPLEMENT
    for kinds in CHOICES.values():
        for kind in kinds:
            _, d = direct(kind)
            model = graph(kind)
            if kind in SUPPLEMENT:
                require(grid_cost(True, _toll(kind))*np.int64(W) == d, "all-pairs symmetries")
            for k, (cx, cy) in enumerate(XY):
                def coordinate(y, x):
                    return ix(max(-13, min(13, y-cy)), max(-13, min(13, x-cx)))
                c = np.array([coordinate(y, 16) for y in range(33)])[:, None]
                j = np.array([[coordinate(y, x) for x in COLS] for y in range(33)])
                require(model.to_leaf[k] == d[c, j], "distance to leaf")
                require(model.to_center[k] == d[j, c], "distance to anchor")


def anchored(base, sources):
    count, n = sources.shape
    # All E016 endpoints and our synthetic tests use multiples of 1/256 m.
    # Use 2^-40 m units nevertheless. All path sums stay integer and < 2^53.
    rows = np.repeat(np.arange(count), n)
    cols = np.tile(np.arange(n), count)
    src = csr_matrix((sources.ravel(), (rows, cols)), shape=(count, n+count))
    graph = csr_matrix((base.data, base.indices, base.indptr), shape=(n, n+count))
    graph = vstack([graph, src], format="csr")
    out = dijkstra(graph, indices=n+np.arange(count), directed=True)[:, :729]
    require(np.array_equal(out, out.astype(np.int64)), "noninteger bound")
    return out.astype(np.int64)


def replay(z, a, b, kind, sign):
    base, cost = direct(kind)
    lo, hi = (a-z, b-z) if sign > 0 else (z-b, z-a)
    if hi.min() < 0:
        return {}
    rights, lefts, keep = [], [], []
    for j, (x, y) in enumerate(XY):
        support = np.zeros((33, 33), bool)
        support[y-12:y+13, x-12:x+13] = True
        if (lo[~support] > 0).any():
            continue
        h = np.where(support, hi, 0)
        l = np.maximum(0, lo)
        rights.append(h[y-13:y+14, x-13:x+14].ravel())
        lefts.append(l[y-13:y+14, x-13:x+14].ravel())
        keep.append(j)
    if not keep:
        return {}
    n = base.shape[0]
    upper = np.full((len(keep), n), 8*S, dtype=np.int64)
    lower = np.zeros_like(upper)
    upper[:, :729], lower[:, :729] = rights, lefts
    if n == 743:
        upper[:, -1] = 0
    g = base*float(W)
    u = anchored(g, upper)
    l = 8*S-anchored(g.T.tocsr(), 8*S-lower)
    return {j: (low, high) for j, low, high in zip(keep, l, u) if (low <= high).all()}


def check(z, a, b, predicted):
    from shape_continuum import branches
    for family, rec in predicted.items():
        audit_action(z/S, rec)
        if family not in CHOICES:
            continue
        actual = {(block.kind, block.sign, int(k)): (lo, hi)
                  for block in branches(z, a, b, family)
                  for k, lo, hi in zip(block.centers, block.lower, block.upper)}
        expect = {(kind, sign, i): pair for kind in CHOICES[family] for sign in (-1, 1)
                  for i, pair in replay(z, a, b, kind, sign).items()}
        require(set(actual) == set(expect), "surviving branches "+family)
        for key, (l, h) in actual.items():
            low, high = expect[key]
            require((l == low) & (h == high), "support "+str(key))
        # Reconstruct the full-grid supports without the production index map.
        p, q = np.full((33, 33), 10*S, dtype=np.int64), np.full((33, 33), -10*S, dtype=np.int64)
        dl, dh = p[:, COLS], q[:, COLS]
        caps = {}
        for (kind, sign, j), (l, h) in expect.items():
            x, y = XY[j]
            a0, b0 = np.zeros_like(p), np.zeros_like(p)
            dst = np.s_[y-13:y+14, x-13:x+14]
            a0[dst], b0[dst] = l.reshape(27, 27), h.reshape(27, 27)
            center_sum = sum(int(b0[y+dy, x+dx]) for dy, dx in product(range(-2, 3), repeat=2)
                             if dx*dx+dy*dy <= 4)
            caps[sign, j] = max(caps.get((sign, j), 0), center_sum)
            if sign < 0:
                a0, b0 = -b0, -a0
            p, q = np.minimum(p, a0), np.maximum(q, b0)
            # For q=1, only positive lower / negative upper bounds matter. Free arc costs
            # are nonnegative and cannot tighten those bounds.
            dl = np.minimum(dl, a0[:, COLS]-b0[:, 16:17])
            dh = np.maximum(dh, b0[:, COLS]-a0[:, 16:17])
        s = rec.support
        require(caps == s.branches, "center envelope")
        require((p == s.low) & (q == s.high), "full coordinate envelope")
        require(np.maximum(dl, 0) == np.maximum(s.dl, 0), "q=1 lower contrast support")
        require(np.minimum(dh, 0) == np.minimum(s.dh, 0), "q=1 upper contrast support")
