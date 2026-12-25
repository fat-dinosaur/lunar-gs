"""Squared risk at the origin and on the unit query square."""
from fractions import Fraction as Q

from area import q, exact, model, verify
from render import render


def positive_area(r, L):
    """Area of Lx|x|+Ly|y| < r in [-1/2,1/2]^2, including zero slopes."""
    if r <= 0:
        return Q(0)
    a, b = (v/2 for v in L)
    if not a*b:
        return min(Q(1), r/(a+b)) if a+b else Q(1)
    def f(u):
        return max(Q(0), u)**2
    return (f(r)-f(r-a)-f(r-b)+f(r-a-b))/(2*a*b)


def decide(spec, proof, worlds, initial, updated):
    """Recheck the certificate and independent physical witnesses on the identical readings."""
    a, b = q(initial), q(updated)
    H, L, _, _, _ = model(spec)
    verdict = verify(spec, proof)
    lo = q(proof["upper"]) if verdict == "excluded" else -H
    heights = [render(spec, w)["z"] for w in worlds]
    if verdict == "excluded" and any(z <= lo for z in heights):
        raise ArithmeticError("witness contradicts exclusion")
    if not heights:
        return dict(status="outer_only")

    gains = [(a-z)**2-(b-z)**2 for z in heights]
    lower = 2*(b-a)*(lo if b >= a else H)+a*a-b*b
    k = 2*abs(b-a)
    mean = lower-k*sum(L)/4
    area = positive_area(lower/k, L) if k else Q(0)
    if lower > min(gains) or not 0 <= area <= 1:
        raise ArithmeticError("inconsistent bound")
    verdict = ("improves" if lower > 0 else "reversible" if min(gains) < 0 < max(gains)
               else "can_harm" if min(gains) < 0 else "unresolved")
    return exact(dict(status=verdict, point_lower=lower, point_witness_gains=gains,
                      area_strict=area, square_mean_lower=mean,
                      square_mean_strict=mean > 0))
