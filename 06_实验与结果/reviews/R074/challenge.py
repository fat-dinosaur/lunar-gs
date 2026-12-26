"""Deterministic mathematical checks. Artificial bounds, no image or seed claims."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (np, must, C, X, Y, D, hull, pivot, prune, solve, close, CROP, TOLL, DX, DY)
from replay import measure
from witness import shape


def graph_test():
    """Full grid Floyd-Warshall distances vs sweeps in both directions."""
    d = np.full((729, 729), 100000, np.int32)
    np.fill_diagonal(d, 0)
    p = np.arange(729)
    for step in (-1, 1):
        for q, factor in ((DX, 1), (DY, 27)):
            i = p[abs(q+step) <= 13]
            d[i, i+step*factor] = np.where(step*q[i] >= 0, 16, 56)
    for a in (-1, 1):
        for b in (-1, 1):
            for x, y in ((DX, DY), (DY, DX)):
                j = 27*(a*y+13)+b*x+13
                d[p, j] = np.minimum(d[p, j], TOLL)
    for k in range(729):
        np.minimum(d, d[:, k, None]+d[None, k], out=d)
    region = CROP[12]
    for start in range(0, 729, 32):
        where = p[start:start+32]
        a = np.full((len(where), 1089), 100000, np.int32)
        a[np.arange(len(where)), region[where]] = 0
        for rev, expected in ((False, d), (True, d.T)):
            estimate = close(a, np.full(len(where), 12), rev)
            must(estimate[:, region] == expected[where], "axis or symmetry cost")


def tiny_pivot():
    """Enumerate all integral worlds of small difference systems, including signed offset edges."""
    u, v, d = np.indices((10, 10, 7)).reshape(3, -1)
    d = d-3
    variables = np.stack([u, v])
    live = 0
    for j in range(512):
        # 0-bound and d-bound have independent endpoints. Each has two terrain nodes.
        lower = np.array([[j % 5, j//9 % 4], [(j//2 % 9)-3, (j//17 % 9)-3]])
        upper = np.minimum(lower+np.array([[j//19 % 6, j//5 % 6],
                                           [j//3 % 6, j//23 % 7]]), 9)
        a, b = j//15 % 5, j//31 % 5
        values = np.stack([variables, variables-d])
        good = ((values >= lower[:, :, None]) & (values <= upper[:, :, None])).all((0, 1))
        good &= (v-u <= a) & (u-v <= b)
        # Independent closure for a pair with edge costs a and b.
        dist = np.array([[0, a], [b, 0]])
        A = (lower[:, None, :]-dist).max(2)
        B = (upper[:, :, None]+dist).min(1)
        r = min(3, min(B[0]-A[1]))
        t = min(3, min(B[1]-A[0]))
        valid = (A <= B).all() and r+t >= 0
        must(bool(good.any()) == bool(valid), "tiny feasibility")
        if not valid:
            continue
        live += 1
        aa, cc = np.maximum(A[0], A[1]-t), np.minimum(B[0], B[1]+r)
        must((aa == variables[:, good].min(1)) & (cc == variables[:, good].max(1)), "tiny extrema")
        must((d[good].min(), d[good].max()) == (-t, r), "shift projection")
        for src, dest in ((0, 1), (1, 0)):
            exact = (variables[dest]-variables[src])[good].max()
            formula = min(dist[src, dest], cc[dest]-aa[src], B[1, dest]-A[1, src])
            must(exact == formula, "shift difference support")
    must(0 < live < 512, "empty controls")
    return live


def holes_example():
    """The exact minimum for an interval union can exceed the convexified minimum."""
    k = C.index((16, 16))
    r = D[k]
    m, n, j = 16*33+16, 16*33+18, 16*33+20
    a = np.zeros(1089, np.int32)
    c = np.where(r <= 12, 240, 0).astype(np.int32)
    a[m], c[n], c[j] = 80, 200, 140
    b = prune(hull(a, c), [(n, 0, 200)])
    index = b.index(1, k)
    low = int(b.a[index, m]-b.c[index, j])
    must(low == -60, "hull value")
    for path in ([80, 40, 0, 16, 32, 0], [168, 184, 200, 170, 140, 100, 50, 0]):
        v = np.asarray(path)[np.minimum(r, len(path)-1)]
        shape(v, k)
        must((v >= a) & (v <= c), "hole witness")
        must(v[n] in (0, 200) and v[m]-v[j] >= 28, "hole disjunction")


def regression():
    """Nested soft sets, genuine full action graph and E019 metrics. Artificial camera boxes."""
    k = C.index((16, 16))
    d = D[k]
    ax = abs(X-16)
    z = 4*(X-2*Y+16)
    a = np.where(d <= 12, np.select([ax == 0, ax == 4, ax == 5], [14, 0, 4], 6), 0)
    c = np.where(d <= 12, np.select([ax == 4, ax == 5], [6, 10], 14), 0)
    lower = np.where(d <= 12, np.where(ax == 0, 14, 6), 0)
    for f in (a, lower, c):
        shape(4*f, k)
    base = hull(4*a, 4*c)
    l = np.where((ax == 4) | (ax == 5), lower*4, -500)
    h = np.full(1089, 500)
    # Two exterior anchors pin the common d to 0.
    l[0], h[1] = 0, 0
    coupled = pivot(base, l, h)
    must(len(coupled.k) == len(base.k) == 1 and coupled.k[0] == k, "center")
    must((coupled.a == lower*4) & (coupled.c == c*4), "nested fields")
    before, after = solve(z, base), solve(z, coupled)
    must((before == 4*np.minimum(a, 6)) & (after == 4*np.minimum(lower, 6)), "expected action")
    comparisons = []
    for action, domain in ((before, base), (before, coupled), (after, coupled)):
        rho = min(domain.ratios(action).values())
        comparisons.append(measure(z, action, 4*c, k, rho))
    must([row["joint"] for row in comparisons] == [True, True, False], "missing joint loss")
    must([row["contrast"] for row in comparisons] == [1200, 1200, 0], "contrast sum")
    return comparisons


if __name__ == "__main__":
    graph_test()
    print("grid 729 x 729, both directions, OK")
    print("tiny feasible", tiny_pivot(), "of 512")
    holes_example()
    print("hole example OK")
    print("regression", regression())
