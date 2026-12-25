"""Outer and attained bounds for joint footprint functionals under one shared budget."""
from bisect import bisect_left
from dataclasses import dataclass
from heapq import heappop, heappush
from math import gcd

from closure import Closure, Empty, Witness, Work, integer, row


@dataclass(frozen=True)
class Range:
    """Numerators in the same units as q.h. Equality does not imply a connected set."""
    lower: int
    low: Witness
    high: Witness
    upper: int

    def __post_init__(self):
        if not self.lower <= self.low.value <= self.high.value <= self.upper:
            raise ArithmeticError("invalid inner/outer order")

    @property
    def exact(self):
        return self.lower == self.low.value and self.upper == self.high.value


def relaxation(model, q, budget, iterations, work):
    """Return (integer upper bound, affordable witness, expensive split witness)."""
    graph = Closure(model, work)
    a = graph.optimize(q)
    if budget is None or a.cost <= budget:
        return a.value, a, a
    b = graph.optimize(q, 0, 1)
    if b.cost > budget:
        raise Empty("minimum joint cost exceeds budget")
    upper, best = a.value, b
    # Intersect the two affine bounds in multiplier space. Each queried multiplier
    # gives a valid outer bound on its own. No assumption of strong duality.
    for _ in range(iterations):
        if upper <= best.value:
            break
        num, den = a.value-b.value, a.cost-b.cost
        if den <= 0 or num < 0:
            raise ArithmeticError("lost multiplier bracket")
        common = gcd(num, den)
        num, den = num//common, den//common
        z = graph.optimize(q, den, num)
        line = den*z.value-num*z.cost
        upper = min(upper, (line+num*budget)//den)
        if z.cost <= budget and z.value > best.value:
            best = z
        if line == den*a.value-num*a.cost or z.cost == budget:
            break
        if z.cost > budget:
            a = z
        else:
            b = z
    if best.value > upper:
        raise ArithmeticError("dual bound violated")
    return upper, best, a


def maximize(model, q, budget, iterations, branches, work):
    """At most 'branches' splits per side. None exhausts the finite search tree."""
    heap, serial, incumbent = [], 0, None

    def add(p):
        nonlocal serial, incumbent
        try:
            upper, w, a = relaxation(p, q, budget, iterations, work)
        except Empty:
            return
        if incumbent is None or w.value > incumbent.value:
            incumbent = w
        if upper > incumbent.value:
            serial += 1
            heappush(heap, (-upper, serial, p, w.labels, a.labels))

    add(model)
    if incumbent is None:
        raise Empty("no joint assignment")
    used = 0
    while heap and -heap[0][0] > incumbent.value and (branches is None or used < branches):
        _, _, p, left, right = heappop(heap)
        # The two witnesses disagree somewhere. Split inside that ordered domain.
        i = max(range(len(q)), key=lambda j: abs(left[j]-right[j]))
        a, b = sorted((bisect_left(p.heights[i], left[i]), bisect_left(p.heights[i], right[i])))
        if a == b:
            raise ArithmeticError("no separating split")
        k = (a+b+1)//2
        for side in (False, True):
            add(p.side(i, k, side))
        work.splits += 1
        used += 1
    return max(incumbent.value, -heap[0][0]) if heap else incumbent.value, incumbent


def bounds(model, q, budget=None, *, iterations=24, branches=0, work=None):
    """q is the signed integer numerator from functional(), or any integer vector.

    With budget=None only the hard local domains and slope graph are enforced.
    branches=0 uses only the root relaxation. branches=None requests exact search.
    """
    q = model.coefficients(q)
    budget = None if budget is None else integer(budget)
    branches = None if branches is None else integer(branches)
    iterations = integer(iterations)
    if min(iterations, branches or 0, budget or 0) < 0:
        raise ValueError("negative resource or iteration limit")
    work = Work() if work is None else work
    upper, high = maximize(model, q, budget, iterations, branches, work)
    neg, w = maximize(model, tuple(-v for v in q), budget, iterations, branches, work)
    return Range(-neg, Witness(-w.value, w.cost, w.labels), high, upper)


def chain(model, q, budget, pair=None):
    """Exact integer DP. Optional pair[i][k][l] is a nonnegative joint transition cost."""
    q, budget = model.coefficients(q), integer(budget)
    if budget < 0:
        raise ValueError("negative budget")
    h, c = model.heights, model.costs
    limits = [None]*(len(h)-1)
    for i, j, d in model.edges:
        if abs(i-j) != 1:
            raise ValueError("DP accepts only consecutive edges")
        a = min(i, j)
        limits[a] = d if limits[a] is None else min(limits[a], d)
    if pair is not None:
        pair = tuple(tuple(map(row, block)) for block in pair)
        if len(pair) != len(limits) or any(
            len(r) != len(h[i]) or any(len(col) != len(h[i+1]) or min(col) < 0 for col in r)
            for i, r in enumerate(pair)
        ):
            raise ValueError("invalid adjacent joint cost matrices")

    def optimize(sign):
        # Each cached prefix ends at a particular label and exact cumulative cost.
        states = {(j, b): (sign*q[0]*h[0][j], None) for j, b in enumerate(c[0]) if b <= budget}
        history = [states]
        for i in range(1, len(h)):
            nxt = {}
            limit = limits[i-1]
            for key, (value, _) in states.items():
                k, spent = key
                for j, z in enumerate(h[i]):
                    if limit is not None and abs(h[i-1][k]-z) > limit:
                        continue
                    b = spent+c[i][j]+(pair[i-1][k][j] if pair is not None else 0)
                    if b > budget:
                        continue
                    v = value+sign*q[i]*z
                    if (j, b) not in nxt or nxt[j, b][0] < v:
                        nxt[j, b] = v, key
            states = nxt
            history.append(states)
        if not states:
            raise Empty("no admissible chain under the budget")
        key = max(states, key=lambda k: states[k][0])
        value, cost = sign*states[key][0], key[1]
        labels = []
        for i in reversed(range(len(h))):
            labels.append(h[i][key[0]])
            key = history[i][key][1]
        return Witness(value, cost, tuple(reversed(labels)))

    lo, hi = optimize(-1), optimize(1)
    return Range(lo.value, lo, hi, hi.value)
