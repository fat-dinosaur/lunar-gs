"""Synthetic checks. No access to measurements."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, permutations, product
import random

from channel import Edge, Problem
from partitions import solve


def validate():
    e = Edge("frame", "p", "q", 1, 2, 0, 1, F(1, 2))
    f = replace(e, left="q", right="r", i=2, j=3)
    tests = {
        "duplicate": lambda: Problem([e, e]),
        "reverse_duplicate": lambda: Problem([e, replace(e, left="q", right="p", i=2, j=1)]),
        "endpoint_mismatch": lambda: Problem([e, replace(f, i=1)]),
        "missing_weight": lambda: Problem([e]),
        "negative_weight": lambda: Problem([replace(e, weight=-1), replace(f, weight=2)]),
        "nonfinite": lambda: Problem([e, replace(f, a=float("inf"))]),
        "bad_mode": lambda: Problem([e, f]).bounds(1, "unshared"),
        "negative_radius": lambda: Problem([e, f]).bounds(-1),
        "overflow": lambda: Problem([e, f], tick="1e-22").bounds(1),
    }
    for key, test in tests.items():
        try:
            test()
        except (ValueError, OverflowError):
            continue
        raise AssertionError(key)
    return sorted(tests)


def oracle(data, k, u):
    """Integer optimum exists by tight-edge anchoring. Enumerate the entire grid."""
    lo, hi = None, None
    for z in product(range(-u, u+1), repeat=k):
        value = 0
        for i, j, a, b, w in data:
            d = z[j]-z[i]
            value += w*(abs(b-d)-abs(a-d))
        lo = value if lo is None else min(lo, value)
        hi = value if hi is None else max(hi, value)
    return lo, hi


def checked(problem, u):
    runs = [problem.bounds(u, mode) for mode in ("fixed", "frame", "edge")]
    for r in runs:
        assert r.exact
        assert r.low == problem.replay(r.argmin, r.mode)
        assert r.high == problem.replay(r.argmax, r.mode)
        assert max(map(abs, r.argmin.values())) <= u
        assert max(map(abs, r.argmax.values())) <= u
    a, b, c = runs
    assert c.lower <= b.lower <= a.lower <= a.nominal <= a.upper <= b.upper <= c.upper
    return runs


def saturation_orders(p):
    """Independent replay of all orderings with residual-scale channel separation."""
    r = max(max(abs(e.a), abs(e.b)) for e in p.edges)
    # For |d|>=r, the plateau is sign(d)*(a-b). Sum the directed coefficients.
    pair = {}
    for e in p.edges:
        i, j = sorted((e.i, e.j))
        if i == j:
            raise ValueError("this argument assumes distinct channels")
        pair[i, j] = pair.get((i, j), 0)+e.weight*(e.a-e.b)*(1 if e.i < e.j else -1)
    vals = []
    for order in permutations(p.nodes):
        ix = {v: j for j, v in enumerate(order)}
        vals.append(sum(x*(1 if ix[j] > ix[i] else -1) for (i, j), x in pair.items()))
    assert max(vals) == -min(vals) and (max(vals) > 0) == any(pair.values())
    for order in (p.nodes, p.nodes[::-1]):
        z = {i: j*r-p.saturation for j, i in enumerate(order)}
        assert p.replay(z) in vals
    return dict(count=len(vals), low=min(vals), high=max(vals), all_pair_means_zero=not any(pair.values()))


def exhaustive(seed=27051, count=320):
    rng = random.Random(seed)
    forest = dense = included = disconnected = 0
    for t in range(count):
        k, u = rng.randint(2, 5), rng.randint(1, 2)
        if t % 8 == 0:
            k = 5
            pairs = [(0, 1), (2, 3), (3, 4)]
            disconnected += 1
        elif t % 8 == 1:
            k = 4
            pairs = list(combinations(range(4), 2))
            dense += 1
        else:
            pairs = [(rng.randrange(k), rng.randrange(k)) for _ in range(rng.randint(1, 10))]
        data = [(i, j, rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(1, 9)) for i, j in pairs]
        exact = oracle(data, k, u)
        a, b, _ = solve(data, u)
        assert (a[0], b[0]) == exact
        if t % 4 == 0:
            af, bf, _ = solve(data, u, force_forest=True)
            assert (af[0], bf[0]) == exact
            forest += 1
        total = sum(t[-1] for t in data)
        # Synthetic score rows with globally unique endpoint IDs.
        edges = [Edge(n//3, 2*n, 2*n+1, i, j, x, y, F(w, total))
                 for n, (i, j, x, y, w) in enumerate(data)]
        p = Problem(edges, tick=1)
        r = checked(p, u)[0]
        assert (r.low*total, r.high*total) == exact
        swapped = Problem([replace(e, a=e.b, b=e.a) for e in edges], tick=1).bounds(u)
        backward = Problem([replace(e, i=e.j, j=e.i, left=e.right, right=e.left, a=-e.a, b=-e.b)
                            for e in edges], tick=1).bounds(u)
        assert (r.low, r.high) == (-swapped.high, -swapped.low) == (backward.low, backward.high)
        if t % 5 == 0:
            shifted = [replace(e, a=e.a+F(1, 23), b=e.b-F(1, 17)) for e in edges]
            rad = F(u)+F(1, 13)
            fine = Problem(shifted, tick=F(1, 23*17*13)).bounds(rad)
            coarse = Problem(shifted, tick=F(1, 10)).bounds(rad)
            assert fine.exact
            assert coarse.lower <= fine.low <= coarse.low <= coarse.high <= fine.high <= coarse.upper
            included += 1
    return dict(seed=seed, trials=count, disconnected=disconnected, complete_four=dense,
                additional_forest=forest, rounded_outer_checks=included)


def small():
    # One triangle. Independent endpoint assignments on its incident edges disagree.
    b = [0, F(5, 4), F(5, 2)]
    triple = [Edge("f", i, j, i, j, 0, b[j]-b[i], F(1, 3)) for i, j in combinations(range(3), 2)]
    p = Problem(triple)
    a, f, e = checked(p, F(1, 2))
    assert a.low == f.low == F(1, 3) and e.low == -F(1, 3)
    # Two frames have opposite ambiguous displacements on the same channels.
    separate = [Edge(i, "left", "right", 3, 4, 0, sign, F(1, 2)) for i, sign in enumerate((-1, 1))]
    q = Problem(separate)
    c, d, _ = checked(q, F(1, 2))
    never = q.critical()
    assert c.low == 0 and d.low == -1 and never["reverse"]["status"] == "never"
    # A zero interval may precede strict sign reversal.
    plateau = Problem([replace(separate[0], b=1), replace(separate[1], a=10, b=11)])
    threshold = plateau.critical()
    for name, value in (("tie", F(1, 2)), ("reverse", F(5))):
        assert threshold[name]["lower"] <= value <= threshold[name]["upper"]
    # Same-channel offsets cancel even for distinct point identifiers.
    same = Problem([Edge(0, "p", "q", 2, 2, 0, 1, 1)])
    assert same.bounds(100).low == 1 and same.critical()["tie"]["status"] == "never"
    return dict(triangle=dict(fixed=a.low, frame=f.low, independent=e.low),
                opposite=dict(fixed=c.low, frame=d.low, critical=never), plateau=threshold)
