"""Check stored optimality certificates without kernels. No optimizer calls."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from support_split import design
from support_split.layout import BASE, WIDTHS, points, require
from support_split.support import discrete_runs, graph


def read(key):
    return [json.loads(s) for s in (HERE/(key + ".jsonl")).read_text("ascii").splitlines()]


def join(a, b):
    return tuple(int(i, 16) | int(j, 16) for i, j in zip(a["edges"], b["edges"], strict=True))


def quadrants(xy):
    return tuple(0 if x*y == 0 else 1 << ((1 if y > 0 else 0) + (2 if x > 0 else 0))
                 for x, y in xy)


def indices(mask):
    return [j for j in range(mask.bit_length()) if mask >> j & 1]


def corner(ids, q):
    out = 0
    for i in ids:
        out |= q[i]
    return out


def objectives(pairs):
    all_scores = [(a + b, min(36*a, 49*b)) for a, b in pairs]
    return max(all_scores), max(all_scores, key=lambda v: v[::-1])


@lru_cache(None)
def reverse(rows, q):
    """Opposite shore recursion. Resolve all B whenever their remaining degree becomes zero."""
    future = [0]
    for m in rows:
        future.append(future[-1] | m)
    qb = q[49:]

    @lru_cache(None)
    def visit(i, usable):
        # Return map (covered quadrants A,B and number B) -> largest number A.
        if not i:
            return {(0, 0, 0): 0}
        out = {}
        for take in (True, False):
            rest = usable & ~rows[i-1] if take else usable
            free = rest & ~future[i-1]
            qa = q[i-1] if take else 0
            add = corner(indices(free), qb)
            for (a, b, m), n in visit(i-1, rest & future[i-1]).items():
                state = a | qa, b | add, m + free.bit_count()
                out[state] = max(out.get(state, -1), n + int(take))
        return out

    scores = visit(49, (1 << 36) - 1)
    result = objectives((n, m) for (a, b, m), n in scores.items() if a == b == 15)
    visit.cache_clear()
    return result


def groups(side):
    sets = set()
    for y, x in product(range(side), repeat=2):
        orbit = 0
        for _ in range(4):
            orbit |= (1 << (y*side + x)) | (1 << (y*side + side - 1 - x))
            y, x = x, side - 1 - y
        sets.add(orbit)
    return tuple(sets)


@lru_cache(None)
def d4_reverse(rows):
    # Enumerate the opposite side's 1024 subsets, explicitly rotate and reflect.
    a, b = groups(7), groups(6)
    poss = []
    for m in range(1 << len(a)):
        am = sum(a[j] for j in indices(m))
        if not corner(indices(am), quadrants(BASE)) == 15:
            continue
        forbidden = 0
        for i in indices(am):
            forbidden |= rows[i]
        bm = sum(o for o in b if not o & forbidden)
        if bm:
            poss.append((am.bit_count(), bm.bit_count()))
    return objectives(poss)


def verify(rows, xy, sol, square):
    require(len(rows) == 49 and all(0 <= f < 1 << 36 for f in rows), "edge mask")
    q = quadrants(xy)

    def witness(p, cover=False):
        a, b = int(p["a"], 16), int(p["b"], 16)
        require(0 <= a < 1 << 49 and 0 <= b < 1 << 36, "mask")
        ii, jj = indices(a), indices(b)
        require(not any(rows[i] & b for i in ii), "not independent")
        if cover:
            require(corner(ii, q) == corner(jj, q[49:]) == 15, "quadrants")
        x, y = len(ii), len(jj)
        require([x, y] == p["n"] and x + y == p["total"]
                and min(36*x, 49*y) == p["balance"], "scores")
        return x + y, min(36*x, 49*y)

    mx = sol["maximum"]
    size = witness(mx)[0]
    mat = mx["matching"]
    require(size + len(mat) == 85, "upper")
    require(len(set(i for i, _ in mat)) == len(set(j for _, j in mat)) == len(mat), "not matching")
    require(all(0 <= i < 49 and 0 <= j < 36 and rows[i] >> j & 1 for i, j in mat), "false edge")
    require(sol["sweep"]["complete"], "unfinished")
    picks = sol["sweep"]["quadrants"]
    require(tuple(witness(picks[k], True) for k in ("count", "fair")) == reverse(rows, q), "quadrant optimum")
    if square:
        out = sol["d4"]
        for p in out.values():
            for key, n in (("a", 7), ("b", 6)):
                require(all(int(p[key], 16) & o in (0, o) for o in groups(n)), "orbit cut")
        require(tuple(witness(out[k], True) for k in ("count", "fair")) == d4_reverse(rows), "D4 optimum")


def artificial():
    # Exactly integral, decreasing, repeated, near-integral and arbitrary-height coincidences.
    u = np.array([[0., .5, 1., 1.5, 2.], [4., 3.5, 3., 2.5, 2.],
                  [np.nextafter(1., 2.), 1.5, 1.5, 1.75, 2.], [5., 5., 5., 5., 5.]])
    v = np.array([[2., 2., 2., 2., 2.], [2., 2.5, 3., 3.5, 4.],
                  [2., 2., 2., 2., 2.], [4., 3.5, 3., 2.5, 2.]])
    rows, a, b = discrete_runs(u, v)
    brute = []
    for i in range(len(u)):
        pix = {(x, y) for x, y in product(range(8), repeat=2)
               if any(abs(u[i, k] - x) < 1 and abs(v[i, k] - y) < 1 for k in range(5))}
        decoded = {(x, y) for y, lo, hi in zip(rows, a[i], b[i]) for x in range(lo, hi+1)}
        require(decoded == pix, "positive weights")
        brute.append(pix)
    g = graph((rows, a, b))
    for i in range(len(u)):
        for j in range(i):
            require((g[j, i] >= 0) == bool(brute[j] & brute[i]), "graph")
    x = np.array([[1., 1.5, 2.], [2.5, 3., 3.5]])
    require(graph(discrete_runs(x, np.ones_like(x)))[0, 1] >= 0, "cross-height witness")
    require(np.all(np.ceil(x[0]) < np.floor(x[1])), "no same-label overlap")
    # Move the second sweep just far enough that column 3 has zero weight for the first.
    x = np.array([[1., 1.5, 2.], [3., 3.5, 4.]])
    require(np.all(np.ceil(x[0]) < np.floor(x[1])), "time")
    require(graph(discrete_runs(x, np.ones_like(x)))[0, 1] < 0, "zero-weight endpoint")


def main():
    artificial()
    rec = {(e["k"], e["width"]): e for e in read("graphs")}
    sols = {tuple(r["tag"]): r for r in read("certificates")}
    allc = read("continuous")
    require(len(rec) == 60 and len(sols) == 304 and len({tuple(r["tag"]) for r in allc}) == 360, "size")
    grouped = {}
    for (k, w), e in rec.items():
        for name in ("original", "uniform", "bands"):
            xy = points(k, w, name, sum(e["slopes"])/2) - [0., 256*k]
            for layer in e[name][0]:
                rows = join(*(r[layer] for r in e[name]))
                doc = sols[k, w, name, layer]
                require(doc["edges"] == sum(m.bit_count() for m in rows), "count")
                verify(rows, xy, doc["solution"], name == "original")
                design(k, w, layout=name, layer=layer)
                if name == "original" and layer == "grid":
                    grouped[k, w] = rows
    for w in WIDTHS:
        rows = [0]*49
        for k in range(-7, 8):
            rows = [a | b for a, b in zip(rows, grouped[k, w])]
        verify(tuple(rows), BASE, sols["shared", w, "original", "grid"]["solution"], True)
    for e in allc:
        k, w, name, pad = e["tag"]
        raw = rec[k, w]
        xy = points(k, w, name, sum(raw["slopes"])/2) - [0., 256*k]
        g = join(*e["tracks"])
        require(sum(x.bit_count() for x in g) == e["edges"], "continuous edge count")
        s = e["solution"]
        if isinstance(s, str):
            require(g == join(*(r[s] for r in raw[name])), "graph reference")
            s = sols[k, w, name, s]["solution"]
        verify(g, xy, s, name == "original")
        design(k, w, layout=name, layer="guard" if pad else "real")
    print("passed", len(sols), len(allc), "opposite shore checks", reverse.cache_info())


if __name__ == "__main__":
    main()
