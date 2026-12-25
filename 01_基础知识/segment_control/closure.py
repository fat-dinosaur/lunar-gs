"""Threshold closures on nonuniform finite height domains. Python ints unless verified."""
from bisect import bisect_left
from dataclasses import dataclass
from functools import reduce
from math import gcd
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


class Empty(ValueError):
    """No joint profile under the specified constraints."""


class CapacityError(OverflowError):
    """Do not pass unverified capacity ranges to the integer max-flow backend."""


def integer(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral):
        raise TypeError("expected integer units; round outward explicitly if needed")
    return int(v)


def row(values):
    return tuple(map(integer, values))


def functional(w, v=None):
    """Return (q, denominator) for a normalized mean or mean minus mean."""
    w = row(w)
    if not w or min(w) < 0 or sum(w) == 0:
        raise ValueError("positive mass required")
    if v is None:
        q, den = w, sum(w)
    else:
        v = row(v)
        if len(v) != len(w) or min(v) < 0 or sum(v) == 0:
            raise ValueError("incompatible nonnegative mass")
        a, b = sum(w), sum(v)
        q = tuple(b*x-a*y for x, y in zip(w, v, strict=True))
        den = a*b
    factor = reduce(gcd, q, den)
    return tuple(x//factor for x in q), den//factor


@dataclass(frozen=True)
class Model:
    """Increasing height lists, (i,j,maximum absolute rise) edges, unary costs."""
    heights: tuple
    edges: tuple
    costs: tuple

    def __init__(self, heights, edges, costs=None):
        h = tuple(map(row, heights))
        if not h or any(not r for r in h):
            raise Empty("a site has no retained candidate")
        if any(x >= y for r in h for x, y in zip(r, r[1:])):
            raise ValueError("sort heights strictly and align costs")
        c = (tuple((0,)*len(r) for r in h) if costs is None else tuple(map(row, costs)))
        if tuple(map(len, c)) != tuple(map(len, h)) or any(min(r) < 0 for r in c):
            raise ValueError("nonnegative unary costs required at every label")
        e = tuple(map(row, edges))
        for i, j, d in e:
            if i == j or not (0 <= i < len(h) and 0 <= j < len(h)) or d < 0:
                raise ValueError("invalid slope edge")
        object.__setattr__(self, "heights", h)
        object.__setattr__(self, "costs", c)
        object.__setattr__(self, "edges", e)

    def side(self, i, k, upper):
        """Partition a domain into indices < k and indices >= k."""
        cut = slice(k, None) if upper else slice(k)
        h, c = list(self.heights), list(self.costs)
        h[i], c[i] = h[i][cut], c[i][cut]
        return Model(h, self.edges, c)

    def coefficients(self, q):
        q = row(q)
        if len(q) != len(self.heights):
            raise ValueError("need one numerator coefficient per site")
        return q


@dataclass(frozen=True)
class Witness:
    value: int
    cost: int
    labels: tuple


@dataclass
class Work:
    graphs: int = 0
    optimizations: int = 0
    flows: int = 0
    splits: int = 0


def reachable(adj, root):
    stack, seen = [root], {root}
    while stack:
        for v in adj[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def cut(free, implications, gains, size):
    """Return a maximum-profit closure on undecided nodes (source=0, sink=1)."""
    scale = reduce(gcd, (gains[v] for v in free), 0)
    if not scale:
        return set()
    delta = {v: gains[v]//scale for v in free}
    hard = sum(map(abs, delta.values()))+1
    # Reserve space for reverse arcs of equal capacity in the residual network.
    if 2*hard >= 2**31:
        raise CapacityError("reduce exact units or switch to a wider validated backend")
    arcs = [(u, v, hard) for u, v in implications]
    arcs.extend((0, v, p) if p > 0 else (v, 1, -p) for v, p in delta.items() if p)
    src, dst, cap = zip(*arcs)
    matrix = csr_matrix((np.array(cap, np.int64), (src, dst)), shape=(size, size))
    result = maximum_flow(matrix, 0, 1, method="dinic")
    residual = (matrix-result.flow).tocsr()
    residual.eliminate_zeros()
    if np.any(residual.data < 0):
        raise ArithmeticError("invalid residual capacities")
    adj = [residual.indices[residual.indptr[i]:residual.indptr[i+1]] for i in range(size)]
    selected = reachable(adj, 0)
    if 1 in selected or any(u in selected and v not in selected for u, v in implications):
        raise ArithmeticError("non-closed cut")
    penalty = sum(max(0, x) for x in delta.values())-sum(delta[v] for v in selected if v != 0)
    if penalty != int(result.flow_value):
        raise ArithmeticError("max-flow / cut mismatch")
    return selected-{0}


class Closure:
    """Compile a fixed graph once; recompute only the unary profits for each multiplier."""
    def __init__(self, model, work):
        self.model, self.work = model, work
        work.graphs += 1
        h = model.heights
        ids, n = [], 2
        for r in h:
            ids.append((0, *range(n, n+len(r)-1), 1))
            n += len(r)-1
        edges = set()
        for nodes in ids:
            edges.update((nodes[k], nodes[k-1]) for k in range(2, len(nodes)-1))
        for i, j, limit in model.edges:
            for a, b in ((i, j), (j, i)):
                for k, z in enumerate(h[a]):
                    req = bisect_left(h[b], z-limit)
                    if req:
                        edges.add((ids[a][k], ids[b][req]))
        adj, rev = [[] for _ in range(n)], [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v)
            rev[v].append(u)
        pinned, forbidden = reachable(adj, 0), reachable(rev, 1)
        if pinned & forbidden:
            raise Empty("slope constraints contradict the retained labels")
        self.free = set(range(n))-pinned-forbidden
        self.pinned, self.ids, self.size = pinned, ids, n
        self.arcs = [(u, v) for u, v in edges if u in self.free and v in self.free]

    def optimize(self, q, a=1, b=0):
        """Maximize a*q.h - b*cost over all slope-feasible assignments."""
        self.work.optimizations += 1
        model = self.model
        gains = [0]*self.size
        for r, c, w, nodes in zip(model.heights, model.costs, q, self.ids, strict=True):
            for k in range(1, len(r)):
                gains[nodes[k]] = a*w*(r[k]-r[k-1])-b*(c[k]-c[k-1])
        if all(gains[v] >= 0 for v in self.free):
            selected = self.free
        elif all(gains[v] <= 0 for v in self.free):
            selected = set()
        else:
            self.work.flows += 1
            selected = cut(self.free, self.arcs, gains, self.size)
        choose = selected | self.pinned
        indices = [sum(v in choose for v in nodes[1:-1]) for nodes in self.ids]
        labels = tuple(r[k] for r, k in zip(model.heights, indices, strict=True))
        if any(abs(labels[i]-labels[j]) > d for i, j, d in model.edges):
            raise ArithmeticError("decoded witness violates an edge")
        cost = sum(r[k] for r, k in zip(model.costs, indices, strict=True))
        return Witness(sum(w*z for w, z in zip(q, labels, strict=True)), cost, labels)
