"""E019 conditional certificates. No truth, identifiers, model fitting or GS."""
from dataclasses import dataclass, field
from fractions import Fraction
import numpy as np

from .support import (B, CENTERS, INNER, J, N, PARAMS, RING, SIGNS, T, U,
                      Support, check, continuous, diff, independent, inputs, shapes)

__all__ = ["estimate", "estimate_codes", "Estimate", "CENTERS", "SIGNS", "PARAMS"]


@dataclass(frozen=True)
class Estimate:
    height_m: np.ndarray = field(repr=False)
    family: str
    signs: tuple
    centers_xy: tuple | None
    halves: tuple
    guaranteed_fraction: Fraction | None
    candidates: int | None
    support: Support = field(repr=False)
    certified_optimum: bool = True

    def compatible(self):
        """Yield sign, (cx,cy), (square,R,K,w,dx,dy,S) in public mask order."""
        if self.support.mask is None:
            raise TypeError("continuous family has no finite keys")
        for s, k, i in zip(*np.nonzero(self.support.mask)):
            yield SIGNS[s], CENTERS[k], PARAMS[i]


def _upper(bound, forward, backward, out, back):
    v = bound.copy()
    for _ in range(N):
        a = v.copy()
        a[:, 1:] = np.minimum(a[:, 1:], v[:, :-1]+forward)
        a[:, :-1] = np.minimum(a[:, :-1], v[:, 1:]+backward)
        a[:, J] = np.minimum(a[:, J], v[:, [16]]+out)
        a[:, 16] = np.minimum(a[:, 16], (v[:, J]+back).min(axis=1))
        if np.array_equal(a, v):
            return v
        v = a
    raise ArithmeticError("failed shortest path closure")


def certify(v, z, sup):
    """Feasibility and directed tight paths prove all coordinate maxima."""
    a, b = np.minimum(0, sup.high), np.maximum(0, sup.low)
    l, h = np.minimum(0, sup.dh), np.maximum(0, sup.dl)
    check((a <= v) & (v <= b), "coordinate constraint")
    check(abs(z+v) <= 4*T, "height cap")
    step = np.diff(z+v, axis=1)
    check(abs(step) <= B, "row slope")
    d = diff(v)
    check((l <= d) & (d <= h), "contrast constraint")
    for sign, seeds in ((1, v == b), (-1, v == a)):
        out, back = (h, l) if sign > 0 else (l, h)
        for _ in range(N):
            seeds[:, 1:] |= seeds[:, :-1] & (step == sign*B)
            seeds[:, :-1] |= seeds[:, 1:] & (step == -sign*B)
            seeds[:, J] |= seeds[:, [16]] & (d == out)
            seeds[:, 16] |= (seeds[:, J] & (d == back)).any(axis=1)
        check(seeds | (sign*v < 0), "missing tight path")
    return True


def solve(z, sup, family):
    slope = np.diff(z, axis=1)
    out = np.maximum(0, sup.dl)
    back = np.maximum(0, -sup.dh)
    up = _upper(np.maximum(0, sup.low), B-slope, B+slope, out, back)
    down = _upper(np.maximum(0, -sup.high), B+slope, B-slope, back, out)
    v = up-down
    certify(v, z, sup)
    signs = tuple(sorted({s for s, _ in sup.branches}))
    indices = sorted({k for _, k in sup.branches if k is not None})
    xy = tuple(CENTERS[k] for k in indices) or None
    halves = tuple(label for i in (0, 1) for c, label in
                   ((-1, "xy"[i]+"<=16"), (1, "xy"[i]+">=16"))
                   if xy and all(c*(pair[i]-16) >= 0 for pair in xy))
    ratios = []
    for (sign, k), cap in sup.branches.items():
        if k is None:
            continue
        check(v[RING[k]] == 0, "true-center annulus")
        moved = int(v[INNER[k]].sum())*sign
        check(0 <= moved <= cap, "inner mean")
        if cap:
            ratios.append(Fraction(moved, cap))
    count = None if sup.mask is None else int(sup.mask.sum())
    return Estimate((z+v)/T, family, signs, xy, halves, min(ratios, default=None), count, sup)


def estimate(initial_m, lower, upper, *, family="registered"):
    """Condition on verified membership in family and coverage by this E016 box.

    Input arrays are absolute float64 metres on the 2^-40 grid. No labels allowed.
    Invalid or empty sets raise; mixed signs in a signed family leave the plane fixed.
    """
    z, a, b = inputs(initial_m, lower, upper)
    if family in ("registered", "marginal"):
        sup = shapes(z, a, b)
        if family == "marginal":
            sup = independent(sup.low, sup.high, sup.branches, sup.mask)
    else:
        sup = continuous(z, a, b, family)
    return solve(z, sup, family)


def estimate_codes(codes, initial_m, *, family="registered"):
    """Use the same single-pair box, or retain the disjoint intervals as an extra contrast."""
    from .outer import outer, from_outer
    return from_outer(initial_m, outer(codes), family=family)
