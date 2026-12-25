"""Independent enumeration. Synthetic instances only."""
from dataclasses import asdict
from itertools import product

import numpy as np

from bounds import bounds, chain
from certify import certify
from closure import CapacityError, Empty, Model, Work, functional


def enumerate_all(p, q, pair=None):
    feasible = {}
    for index in product(*(range(len(r)) for r in p.heights)):
        z = tuple(p.heights[i][j] for i, j in enumerate(index))
        if any(abs(z[i]-z[j]) > d for i, j, d in p.edges):
            continue
        cost = sum(p.costs[i][j] for i, j in enumerate(index))
        if pair is not None:
            cost += sum(pair[i][index[i]][index[i+1]] for i in range(len(z)-1))
        feasible[z] = (sum(a*b for a, b in zip(q, z, strict=True)), cost)
    return feasible


def check(call, allowed, exact=False):
    try:
        r = call()
    except Empty:
        assert not allowed
        return False
    assert allowed
    scores = [pair[0] for pair in allowed.values()]
    for w in (r.low, r.high):
        assert allowed[w.labels] == (w.value, w.cost)
    assert r.lower <= min(scores) <= r.low.value <= r.high.value <= max(scores) <= r.upper
    if exact:
        assert r.exact and (r.lower, r.upper) == (min(scores), max(scores))
    return not r.exact


def random_checks(count=600, seed=27031):
    rng = np.random.default_rng(seed)
    work = Work()
    totals = dict(trials=count, seed=seed, chains=0, cycles=0, nonnegative=0, mixed=0,
                  singletons=0, empty_geometry=0, empty_budget_only=0,
                  feasible_budget=0, root_gap=0, one_split_gap=0, pair_chains=0)
    for trial in range(count):
        n = int(rng.integers(3, 8))
        cyclic = bool(trial % 2)
        totals["cycles" if cyclic else "chains"] += 1
        edges = [(i, i+1, rng.integers(0, 5)) for i in range(n-1)]
        if cyclic:
            edges.append((n-1, 0, rng.integers(0, 5)))
        h, c = [], []
        for _ in range(n):
            labels = set(rng.choice(np.arange(-4, 7), rng.integers(1, 5), replace=False))
            if trial % 4 < 2:
                labels.add(0)
            h.append(sorted(labels))
            c.append(rng.integers(0, 8, len(labels)))
        p = Model(h, edges, c)
        totals["singletons"] += int(any(len(r) == 1 for r in h))
        q = rng.integers(0, 6, n)
        q[0] = 1
        if trial % 3:
            q[-1] = -2
            totals["mixed"] += 1
        else:
            totals["nonnegative"] += 1
        q = p.coefficients(q)
        free = enumerate_all(p, q)
        check(lambda: bounds(p, q, work=work), free, exact=True)
        totals["empty_geometry"] += int(not free)
        if free:
            costs = sorted(c for _, c in free.values())
            B = max(0, int(rng.choice(costs))+int(rng.integers(-2, 3)))
        else:
            B = 100
        allowed = {z: entry for z, entry in free.items() if entry[1] <= B}
        totals["empty_budget_only"] += int(bool(free) and not allowed)
        totals["feasible_budget"] += int(bool(allowed))
        totals["root_gap"] += int(check(lambda: bounds(p, q, B, work=work), allowed))
        totals["one_split_gap"] += int(check(lambda: bounds(p, q, B, branches=1, work=work), allowed))
        check(lambda: bounds(p, q, B, branches=None, work=work), allowed, exact=True)
        # Even terminating before the first dual update must enclose the exact range.
        check(lambda: bounds(p, q, B, iterations=0, branches=1, work=work), allowed)
        if not cyclic:
            check(lambda: chain(p, q, B), allowed, exact=True)
            pair = [rng.integers(0, 4, (len(h[i]), len(h[i+1]))).tolist() for i in range(n-1)]
            joint = enumerate_all(p, q, pair)
            B2 = B+2*n
            allowed2 = {z: e for z, e in joint.items() if e[1] <= B2}
            check(lambda: chain(p, q, B2, pair), allowed2, exact=True)
            totals["pair_chains"] += 1
    assert min(totals[k] for k in totals if k not in ("seed", "one_split_gap")) > 0
    totals["work"] = asdict(work)
    return totals


def rejected():
    p = Model(((0, 1),)*3, [(0, 2, 0)])
    cases = [
        ("empty_candidate", Empty, lambda: Model([()], [])),
        ("invalid_labels", ValueError, lambda: Model([(1, 0)], [])),
        ("no_joint_assignment", Empty, lambda: bounds(Model([(0,), (2,)], [(0, 1, 1)]), [1, 0])),
        ("missing_mass", ValueError, lambda: functional([0, 0])),
        ("negative_mass", ValueError, lambda: functional([1, -1])),
        ("float_implicit", TypeError, lambda: bounds(p, [1., 0, 0])),
        ("wrong_dimension", ValueError, lambda: bounds(p, [1])),
        ("wrong_chain", ValueError, lambda: chain(p, [1, 0, 0], 5)),
        ("budget", ValueError, lambda: bounds(p, [1, 0, 0], -1)),
        ("unsupported_capacity", CapacityError, lambda: bounds(p, [2**32, -1, 1])),
    ]
    for name, error, call in cases:
        try:
            call()
        except error:
            continue
        raise AssertionError(name)
    r = bounds(p, [1, 0, -1])
    assert certify(r, 1, 0)["status"] == "reject_missing_coverage"
    assert certify(r, 1, 0, model_covered=True)["status"] == "certified_within_model"
    return [name for name, _, _ in cases]


def continuous_checks(seed=27031, count=48):
    """Enumerate mode combinations; independent continuous LP over each box."""
    import warnings
    from scipy.optimize import linprog, OptimizeWarning
    from continuous import from_bins, strip
    from fractions import Fraction

    rng = np.random.default_rng(seed+1)
    lp = feasible = 0
    for _ in range(count):
        n = int(rng.integers(2, 5))
        bins = []
        for i in range(n):
            a = int(rng.integers(-4, 0))
            b = int(rng.integers(0, 4))
            bins.append([(a, a+int(rng.integers(1, 5)), int(rng.integers(3))),
                         (b, b+int(rng.integers(3)), int(rng.integers(3)))])
        edges = [(i, i+1, int(rng.integers(1, 5))) for i in range(n-1)]
        if n > 2:
            edges.append((n-1, 0, 3))
        A, rhs = [], []
        for i, j, limit in edges:
            v = np.zeros(n)
            v[i], v[j] = 1., -1.
            A.extend((v, -v))
            rhs.extend((limit, limit))
        p = from_bins(bins, edges)
        q = p.coefficients(rng.integers(-3, 4, n))
        B = int(rng.integers(0, 2*n+1))
        extrema = []
        for box in product(*bins):
            if sum(t[2] for t in box) > B:
                continue
            for sign in (1, -1):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=OptimizeWarning,
                                            message="Unrecognized options.*threads.*")
                    sol = linprog(sign*np.array(q), A_ub=A, b_ub=rhs,
                                  bounds=[t[:2] for t in box], method="highs-ds", options={"threads": 1})
                lp += 1
                assert sol.success or sol.status == 2
                if sol.success:
                    extrema.append(sign*sol.fun)
        try:
            r = bounds(p, q, B, branches=None)
        except Empty:
            assert not extrema
            continue
        assert r.exact and extrema
        np.testing.assert_allclose([r.lower, r.upper], [min(extrema), max(extrema)], atol=1e-8, rtol=0.)
        feasible += 1
    h = [[0, 8], [0, 8]]
    lo, hi = strip(h, [0, 1], 2, [1])
    assert (lo, hi) == (Fraction(-1, 2), Fraction(17, 2))
    assert strip([[0, 8], [2, 10]], [0, 1], 2, [1]) == (1, 9)
    assert strip([[2, 4], [2, 3]], [0, 2], 0, [1]) == (2, 2)
    assert strip([[0], [0], [1]], [0, 1, 2], 1, [1, 3]) == (Fraction(5, 16), Fraction(7, 16))
    return dict(trials=count, feasible=feasible, linear_programs=lp, seed=seed+1,
                flat_modes_continuous=[str(lo), str(hi)], flat_modes_discrete=[0, 8])
