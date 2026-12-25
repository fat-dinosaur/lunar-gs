"""Paired MAE of weighted oriented height differences under common channel biases."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, lcm
from numbers import Integral

import numpy as np

from partitions import solve


def q(x):
    if isinstance(x, (bool, np.bool_)):
        raise TypeError("numeric scalar required")
    if isinstance(x, Integral):
        return Fraction(int(x))
    if isinstance(x, (np.floating, float)):
        if not np.isfinite(x):
            raise ValueError("residuals must be finite")
        return Fraction(*x.as_integer_ratio())
    if isinstance(x, (str, Fraction)):
        return Fraction(x)
    raise TypeError("pass integers, decimal strings, binary floats or Fraction")


@dataclass(frozen=True)
class Edge:
    frame: object
    left: object
    right: object
    i: int
    j: int
    a: object
    b: object
    weight: object


@dataclass(frozen=True)
class Report:
    mode: str
    nominal: Fraction
    lower: Fraction
    low: Fraction
    high: Fraction
    upper: Fraction
    argmin: dict
    argmax: dict
    queries: int

    @property
    def exact(self):
        return self.lower == self.low and self.high == self.upper

    @property
    def sign(self):
        return "A" if self.lower > 0 else "B" if self.upper < 0 else "undecided"


def _key(mode, idx, channel, frame):
    if mode == "fixed":
        return channel
    if mode == "frame":
        return frame, channel
    if mode == "edge":
        return idx, channel
    raise ValueError("mode must be fixed, frame or edge")


class Problem:
    """Use Edge(a,b) = (prediction - nominal label) differences, right minus left.

    Weights must sum to one exactly. Use Fraction(1, inv_weight) rather than
    decimal approximations of design weights. tick is in metres.
    """
    def __init__(self, edges, tick="0.0000001"):
        self.tick = q(tick)
        if self.tick <= 0:
            raise ValueError("nonpositive tick")
        normalized, pairs, channel = [], set(), {}
        for e in edges:
            i, j = e.i, e.j
            if any(not isinstance(v, Integral) or isinstance(v, bool) for v in (i, j)):
                raise TypeError("use integer channel IDs")
            key = (e.frame, frozenset((e.left, e.right)))
            if e.left == e.right or key in pairs:
                raise ValueError("duplicate or self observation edge")
            pairs.add(key)
            for x, k in ((e.left, i), (e.right, j)):
                if channel.setdefault((e.frame, x), k) != k:
                    raise ValueError("a shared endpoint changed channel")
            w = q(e.weight)
            if w <= 0:
                raise ValueError("weights must be positive")
            normalized.append(Edge(e.frame, e.left, e.right, int(i), int(j), q(e.a), q(e.b), w))
        if sum(e.weight for e in normalized) != 1:
            raise ValueError("weights must sum to one; never silently rescale or drop edges")
        self.nodes = tuple(sorted(set(channel.values())))
        if len(self.nodes) > 5:
            raise ValueError("at most five channels")
        self.edges = tuple(normalized)
        self.den = lcm(*(e.weight.denominator for e in self.edges))
        terms, trunc = [], Fraction(0)
        for e in self.edges:
            a, b = round(e.a/self.tick), round(e.b/self.tick)
            terms.append((e.i, e.j, a, b, int(e.weight*self.den)))
            trunc += e.weight*(abs(e.a-a*self.tick)+abs(e.b-b*self.tick))
        self.terms = tuple(terms)
        self.truncation = trunc
        self.nominal = sum(e.weight*(abs(e.b)-abs(e.a)) for e in self.edges)
        self.saturation = Fraction(len(self.nodes)-1, 2)*max(max(abs(e.a), abs(e.b)) for e in self.edges)

    def replay(self, biases, mode="fixed"):
        value = Fraction(0)
        for idx, e in enumerate(self.edges):
            x = q(biases[_key(mode, idx, e.i, e.frame)])
            y = q(biases[_key(mode, idx, e.j, e.frame)])
            value += e.weight*(abs(e.b-(y-x))-abs(e.a-(y-x)))
        return value

    def _units(self, radius, mode):
        grouped = {}
        for idx, e in enumerate(self.edges):
            key = _key(mode, idx, 0, e.frame)
            grouped.setdefault(key, []).append(idx)
        lo = hi = queries = 0
        argmin, argmax = {}, {}
        for indices in grouped.values():
            idx = indices[0]
            left, right, count = solve([self.terms[i] for i in indices], radius)
            queries += count
            lo += left[0]
            hi += right[0]
            for out, z in ((argmin, left[1]), (argmax, right[1])):
                for k, t in z.items():
                    if abs(t) > radius:
                        raise ArithmeticError("invalid witness")
                    out[_key(mode, idx, k, self.edges[idx].frame)] = self.tick*t
        return self.tick*lo/self.den, self.tick*hi/self.den, argmin, argmax, queries

    def bounds(self, u, mode="fixed"):
        u = q(u)
        if u < 0:
            raise ValueError("negative bias radius")
        radius = u//self.tick
        lo, hi, argmin, argmax, count = self._units(radius, mode)
        error = self.truncation+4*(u-radius*self.tick)
        low, high = self.replay(argmin, mode), self.replay(argmax, mode)
        if abs(low-lo) > self.truncation or abs(high-hi) > self.truncation:
            raise ArithmeticError("witness mismatch")
        if low > self.nominal:
            low, argmin = self.nominal, dict.fromkeys(argmin, Fraction(0))
        if high < self.nominal:
            high, argmax = self.nominal, dict.fromkeys(argmax, Fraction(0))
        outer = (lo-error, hi+error) if u else (self.nominal, self.nominal)
        if not outer[0] <= low <= self.nominal <= high <= outer[1]:
            raise ArithmeticError("invalid enclosure")
        return Report(mode, self.nominal, outer[0], low, high, outer[1], argmin, argmax, count)

    def critical(self):
        """Threshold brackets for the fixed-channel problem. Never force a sign decision."""
        if not self.nominal:
            return {"status": "nominal_tie", "tie": (0, 0), "reverse": None}
        top = ceil(self.saturation/self.tick)
        cache = {}

        def evaluate(k):
            if k not in cache:
                lo, hi, *_ = self._units(k, "fixed")
                cache[k] = lo if self.nominal > 0 else -hi
            return cache[k]

        def threshold(strict):
            def passed(k, adverse):
                score = evaluate(k)+adverse*self.truncation
                return score < 0 if strict else score <= 0

            def first(adverse):
                if not passed(top, adverse):
                    return None
                left, right = -1, top
                while right-left > 1:
                    mid = (left+right)//2
                    if passed(mid, adverse):
                        right = mid
                    else:
                        left = mid
                return right

            possible, sufficient = first(-1), first(1)
            if possible is None:
                return {"status": "never"}
            left = self.tick*max(0, possible-1)
            if sufficient is None:
                return {"status": "unresolved", "lower": left}
            return {"status": "bracket", "lower": left, "upper": self.tick*sufficient}

        return dict(status="strict_nominal", tie=threshold(False), reverse=threshold(True),
                    saturation=self.saturation, radius_queries=len(cache))
