"""Extra validation with exact random paths and unpruned 7-event orders."""
from fractions import Fraction as F
from itertools import permutations
from random import Random
import sys
from run import Search, js, save, csv_bytes
from model import Instance, View, Model, physical_check, holds, require
from scenes import SEED, L, render, witness, suite
from capacity import strengthened
from check import pack, unpack, union, leaf, replay, interval, verify, HERE
import json


def unpruned(m):
    # Include all permutations that keep each of the two camera streams ordered.
    for order in permutations(range(m.n)):
        rank = {v: i for i, v in enumerate(order)}
        if all(rank[a] < rank[b] for r in m.routes for a, b in zip(r, r[1:])):
            yield order


def all_orders():
    old = json.loads((HERE/"proofs.json").read_bytes())
    outputs = {}
    for case, _ in suite():
        if case.name not in ("AB2", "gray2", "flat2", "flip2"):
            continue
        m = Model(case)
        search = Search(m)
        plus, minus = [], []
        for order in unpruned(m):
            rows = m.rows(order=order)
            for sign, bucket in ((1, plus), (-1, minus)):
                obj = tuple(sign*x for x in m.objective())
                cert, _, val = search.solve(obj, rows)
                bucket.append(cert)
                if val is None and sign == 1:
                    minus.append(cert)
                    break
        outputs[case.name] = pack([plus, minus])
        original = verify(m, unpack(old[case.name]))
        bounds = []
        for sign, seq in zip((1, -1), (plus, minus), strict=True):
            obj = tuple(sign*x for x in m.objective())
            b = union(leaf(m, obj, leaf_cert, order=order) for order, leaf_cert
                      in zip(unpruned(m), seq, strict=True))
            bounds.append(None if b is None else b*sign)
        require(len(plus) == len(minus) == 140 and tuple(bounds) == original["inner"], "unpruned extrema")
        print(case.name, "140 shuffles", interval(bounds))
    return {"unpruned.json": js(outputs)}


def random_case(j):
    rand = Random(SEED+j)
    # Quarter-metre segments, continuous height, independent brightness per segment.
    heights = {0: F(rand.randint(-12, 12), 16)}
    for sign in (-1, 1):
        for k in range(1, 49):
            heights[k*sign] = heights[(k-1)*sign]+F(rand.randint(-4, 4), 32)
    path = [(F(i, 4), F(i+1, 4), heights[i], heights[i+1], F(rand.randint(0, 4), 4))
            for i in range(-48, 48)]
    views, shifts = [], []
    for k, s in enumerate([F(0), F(1), F(-3, 2)][:2+j%2]):
        t = F(rand.randint(-3, 3), 16)
        pad = F(j%4, 32)
        edges = tuple(F(i, 2)+F(k, 8) for i in range(-4, 5, 2))
        mass = render(path, edges, s, t, F(j%3, 100))
        views.append(View(s, (t-pad, t+pad), edges, mass))
        shifts.append(t)
    return Instance(f"random{j}", tuple(views), other_queries=(F(-2, 5), F(2, 5))), (path, shifts)


def fuzz():
    rows = []
    for j in range(120):
        case, truth = random_case(j)
        m = strengthened(case)
        point = witness(m, truth)
        count = physical_check(m, point)
        solve = Search(m)
        pair = [solve.root(k, False)[0] for k in (1, -1)]
        lo, hi = verify(m, {"proof": {"core": pair}, "witnesses": []})["bounds"]["core"]
        require(lo is not None and hi is not None and lo <= point[0] <= hi, "outer missed known point")
        extra = strengthened(case, (lo, hi))
        physical_check(extra, point)
        cut_count = 0
        # Test the worst face for every pair of positive and negative projection gauges.
        for (a, b), band in m.band.items():
            mask = sum(1 << k for k, (i, p) in enumerate(zip(m.channels[a], m.channels[b])) if point[i] < point[p])
            for ip in range(len(band)):
                for im in range(len(band)):
                    require(holds(m.cut((a, b, ip, im, mask)), point), "invalid mixed-gauge cut")
                    cut_count += 1
        rows.append(dict(scene=j, seed=SEED+j, views=len(case.views), events=m.n, cuts=cut_count,
                         exact_segments=count, anchor=str(point[0]), outer_lo=str(lo), outer_hi=str(hi),
                         fallback=solve.count["fallback"]))
    print(len(rows), "continuous paths", sum(x["cuts"] for x in rows), "faces checked")
    return {"random.csv": csv_bytes(rows)}


if __name__ == "__main__":
    save({**all_orders(), **fuzz()}, sys.argv[1:] == ["--create"])
