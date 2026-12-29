"""R255. Candidate-independent feasible set for an adversarial LP."""
from fractions import Fraction as F
from itertools import combinations, permutations

from simplex import maximum


def circuits(rows):
    """Find minimal supports by elimination, not by any grid-specific identity."""
    for size in range(1, min(len(rows), len(rows[0])+1)+1):
        for ids in combinations(range(len(rows)), size):
            a = [list(map(F, col)) for col in zip(*(rows[i] for i in ids))]
            pivots = []
            for j in range(size):
                k = len(pivots)
                pos = next((i for i in range(k, len(a)) if a[i][j]), None)
                if pos is None:
                    continue
                a[k], a[pos] = a[pos], a[k]
                a[k] = [v/a[k][j] for v in a[k]]
                for i in range(len(a)):
                    if i != k and a[i][j]:
                        a[i] = [v-a[i][j]*w for v, w in zip(a[i], a[k])]
                pivots.append(j)
            if len(pivots) == size-1 and pivots == list(range(size-1)):
                weights = [-a[i][-1] for i in pivots] + [F(1)]
                if all(weights):
                    assert all(sum(w*rows[i][k] for i, w in zip(ids, weights)) == 0
                               for k in range(len(rows[0])))
                    yield ids, weights


def linear_parts(knots):
    for (left, y0), (right, y1) in zip(knots, knots[1:]):
        assert left < right and min(y0, y1) >= 1
        yield left, right, y0, F(y1-y0, right-left)


def challenge(rows, low, high, *, omit_last=False):
    """Maximise unnormalised excess. Low and high candidate curves meet at 1."""
    assert low[0][0] == 0 and low[-1] == high[0] and high[0][0] == 1
    parts = list(linear_parts(low))
    p = len(rows[0])
    best = [None]*(len(parts)+1)
    counts = {"supports": 0, "lp": 0}
    for ids, weights in circuits(rows):
        k = len(ids)
        if k <= 2:  # no amplification for zero and proportional rows
            continue
        counts["supports"] += 1
        w = list(map(abs, weights))
        total = sum(w)
        # Witness indexed by 0 is fixed at zero. All other coordinates are free.
        n = 2*p*(k-1)

        def vec(i, j):
            result = [0]*n
            if j:
                start = 2*p*(j-1)
                for t, a in enumerate(rows[i]):
                    result[start+2*t:start+2*t+2] = [a, -a]
            return result

        def diff(i, j, t):
            return [a-b for a, b in zip(vec(i, j), vec(i, t))]

        diameter = [(diff(i, j, t), 2) for i in range(len(rows)-int(omit_last))
                    for j, t in permutations(range(k), 2)]
        obj = [sum(v*weights[j] for j, v in enumerate(col))
               for col in zip(*(vec(i, j) for j, i in enumerate(ids)))]
        # For theta >= 1 all penalties can be dropped except theta itself.
        value, _ = maximum(obj, diameter)
        counts["lp"] += 1
        excess = max(value - theta*(total-mass) - target*mass
                     for theta, target in high for mass in (min(w), total))
        best[-1] = excess if best[-1] is None else max(best[-1], excess)

        # For theta <= 1 a singleton error charge is worst after relaxation.
        for charged in range(k):
            rest = [j for j in range(k) if j != charged]
            mass = w[charged]
            constraints = [(a + [0]*k, b) for a, b in diameter]
            for idx, j in enumerate(rest):
                sign = 1 if weights[j] > 0 else -1
                suffix = [0]*(k-1) + [-1]
                suffix[idx] = -1
                for t in range(k):
                    if t != j:
                        delta = [v*sign for v in diff(ids[j], j, t)]
                        constraints.append((delta+suffix, None))
            for piece, (left, right, y0, slope) in enumerate(parts):
                c = obj + [-w[j] for j in rest] + [-(total-mass)-slope*mass]
                rhs = [(a, 1+left if b is None else b) for a, b in constraints]
                rhs.append(([0]*(n+k-1)+[1], right-left))
                v, _ = maximum(c, rhs)
                counts["lp"] += 1
                excess = v - left*(total-mass) - y0*mass
                prev = best[piece]
                best[piece] = excess if prev is None else max(prev, excess)
    counts["max_excess"] = [str(v) for v in best]
    return counts
