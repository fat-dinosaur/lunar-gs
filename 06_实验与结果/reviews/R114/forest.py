"""Exact fixed-geometry feasibility for two independent sets of scalar box integrals.

Input bins are numbered in ground order. Each tuple (i, j, p, q) gives the two
positive projected lengths of one affine piece in bins i, j. The gray value
may vary measurably. No blur coupling, integer gray grid or continuity test.
"""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction as F


def rational(x):
    if type(x) not in (int, F):
        raise TypeError("use int or Fraction")
    return F(x)


@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F
    left: bool = True
    right: bool = True

    def __post_init__(self):
        object.__setattr__(self, "lo", rational(self.lo))
        object.__setattr__(self, "hi", rational(self.hi))

    def __bool__(self):
        return self.lo < self.hi or (self.lo == self.hi and self.left and self.right)

    def clip(self, cap):
        # Intersection with [0, cap]. An original open endpoint stays open on a tie.
        return Interval(max(0, self.lo), min(cap, self.hi),
                        self.lo < 0 or self.left, self.hi > cap or self.right)

    def minus(self, child):
        return Interval(self.lo-child.hi, self.hi-child.lo,
                        self.left and child.right, self.right and child.left)


def send(required, edge):
    """Return a parent contribution interval, or None for an impossible edge."""
    pieces = sorted(edge, key=lambda pq: pq[1]/pq[0])
    d = required.clip(sum(p for p, q in pieces))
    if not d:
        return None

    def fill(amount, order):
        value = F(0)
        for p, q in order:
            take = min(amount, p)
            value += take*q/p
            amount -= take
            if amount == 0:
                break
        return value

    return Interval(fill(d.lo, pieces), fill(d.hi, reversed(pieces)), d.left, d.right)


def feasible(left, right, pieces):
    """Decide nonempty support. Bin limits are *integrals*, not averages."""
    demand = list(left)+list(right)
    if not all(demand):
        return False
    graph = [{} for _ in demand]
    prev_i = prev_j = 0
    for i, j, p, q in pieces:
        p, q = rational(p), rational(q)
        if p == q == 0:
            continue
        if not (prev_i <= i < len(left) and prev_j <= j < len(right) and min(p, q) > 0):
            raise ValueError("require ordered bin indices and positive projected lengths")
        prev_i, prev_j = i, j
        b = len(left)+j
        graph[i].setdefault(b, []).append((p, q))
        graph[b].setdefault(i, []).append((q, p))

    # A leaf may become an isolated root while waiting in the queue.
    leaves = deque(i for i, adj in enumerate(graph) if len(adj) <= 1)
    done = 0
    while leaves:
        i = leaves.popleft()
        done += 1
        if not graph[i]:
            if not demand[i].clip(0):
                return False
            continue
        parent, edge = graph[i].popitem()
        message = send(demand[i], edge)
        if message is None:
            return False
        demand[parent] = demand[parent].minus(message)
        del graph[parent][i]
        if len(graph[parent]) == 1:
            leaves.append(parent)
    if done != len(graph):
        raise ValueError("not a forest")
    return True


def main():
    def point(x):
        return Interval(x, x)

    def check(ok):
        if not ok:
            raise AssertionError("forest example")

    # Single merged edge. Recover the two gray values algebraically as an oracle.
    edge = [(0, 0, 1, 1), (0, 0, 1, 3)]
    reverse = [(j, i, q, p) for i, j, p, q in edge]
    for i in range(5):
        for j in range(9):
            x, y = F(i, 2), F(j, 2)
            expected = 0 <= (3*x-y)/2 <= 1 and 0 <= (y-x)/2 <= 1
            check(feasible([point(x)], [point(y)], edge) == expected)
            check(feasible([point(y)], [point(x)], reverse) == expected)
    u = Interval(1, F(3, 2), right=False)
    check(feasible([u], [point(1)], edge))
    check(not feasible([u], [point(F(7, 2))], edge))

    # Two children supply a total in (1/4, 1). Neither endpoint can be used.
    children = [Interval(0, F(1, 2), left=False), Interval(F(1, 4), F(1, 2), right=False)]
    star = [(0, 0, 1, 1), (0, 1, 1, 1)]
    for x, ok in ((F(1, 4), False), (F(3, 4), True), (1, False)):
        check(feasible([point(x)], children, star) == ok)

    # Three-edge chain plus an independent component at a simultaneous boundary.
    pieces = [(0, 0, 1, 1), (1, 0, 1, 2), (1, 1, 2, 1), (2, 2, 1, 1)]
    left = [point(F(1, 2)), point(F(7, 4)), point(0)]
    right = [point(1), point(F(3, 4)), point(0)]
    check(feasible(left, right, pieces))
    check(not feasible(left, right[:2]+[point(1)], pieces))
    left[1] = Interval(0, F(7, 4), right=False)
    check(not feasible(left, right, pieces))
    print("forest: 90 exact two-piece comparisons and 8 boundary/component cases passed")


if __name__ == "__main__":
    main()
