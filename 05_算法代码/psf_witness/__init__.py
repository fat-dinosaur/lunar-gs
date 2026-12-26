"""Construct and verify nonzero-width E018 feasible displacement intervals."""
from .proof import D, VERSION, inputs, merge, require, verify

__all__ = ("certify", "verify", "intervals", "bracket")


def certify(y, z, eps):
    """Use only the observations and radius. The old outer proof is saved separately."""
    from psf_displacement import certify as exclude, verify as check_outer
    a, b, e = inputs(y, z, eps)
    outer = exclude(a, b, e)
    lo, hi = check_outer(a, b, e, outer)
    level = max(0, max(a+b)-e)
    value, pieces, calls = None, [], 0
    if level <= min(1, min(a+b)+e):
        value = [level.numerator, level.denominator]
        inner = [[-.5, .5]]
    elif outer["status"] != "conflict":
        from .search import search
        if e < 2.**-28:
            from fractions import Fraction
            from .correction import lift
            guides, calls = search(a, b, Fraction(1, 1 << 28), int(lo*D), int(hi*D), budget=58)
            pieces, additional = lift(a, b, guides, 64-calls)
            calls += additional
        else:
            pieces, calls = search(a, b, e, int(lo*D), int(hi*D))
        inner = merge((p["left"], p["right"]) for p in pieces)
    else:
        inner = []
    return dict(version=VERSION, constant=value, pieces=pieces, intervals=inner,
                lp_calls=calls, outer_proof=outer)


def intervals(y, z, eps):
    """Union of certified intervals only. [] means no inner segment proved."""
    proof = certify(y, z, eps)
    return [tuple(pair) for pair in proof["intervals"]]


def bracket(y, z, eps, proof):
    """Replay inner and outer certificates; measure unresolved length in grid units."""
    from psf_displacement import verify as check_outer
    inner = verify(y, z, eps, proof)
    outer = proof.get("outer_proof")
    lo, hi = check_outer(y, z, eps, outer)
    if outer["status"] == "conflict":
        require(not inner, "contradictory exclusion")
        return dict(outer=None, inner=[], inside=0., outside=0., gap=0., unresolved=[])
    require(all(lo <= a <= b <= hi for a, b in inner), "contradictory certificates")
    unresolved, cursor = [], lo
    for left, right in inner:
        if cursor < left:
            unresolved.append((cursor, left))
        cursor = right
    if cursor < hi:
        unresolved.append((cursor, hi))
    length = sum((b-a for a, b in inner), 0.)
    return dict(outer=(lo, hi), inner=inner, inside=length, outside=hi-lo, gap=hi-lo-length,
                unresolved=unresolved)
