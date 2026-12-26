"""Extra, post-plan bounds. Fixed coefficients are checked without optimization."""
from fractions import Fraction as Q
from functools import cache
from math import isqrt

from limits import c0, decimal, pi0, require

# Divide by 10^7. Orders -m through m. Key +/-1 denotes how to combine the edges.
P = {
    (4, 1): [-73311, 219772, -615590, 1611314, -6182646, -16122849,
             1564089, -531180, 175942],
    (4, -1): [71076, -272445, 716909, -1751221, 6280907, -3878600,
              -1589340, 561658, -144685],
    (8, 1): [-2332, 6926, -19319, 47243, -114433, 271722, -649604, 1634562,
             -6176179, -16175358, 1633137, -646870, 269882, -111236, 45474,
             -16302, 5489],
    (8, -1): [4233, -16207, 41966, -94003, 196879, -401149, 819670, -1799582,
              6251202, -3759448, -1789056, 808705, -389668, 185127, -82740,
              31897, -8381],
}
GRID = 256
UNIT = 10**30
DEN = 10**130


@cache
def gaussian(j):
    """Normal CDF at j/(GRID σ), scaled by UNIT. Error <2 units."""
    if j < 0:
        return UNIT - gaussian(-j)
    if j >= 12*GRID:
        return UNIT
    a, b = 4*j, 3*GRID
    term = integrated = DEN
    for k in range(1, 1025):
        term = term*a*a//(2*b*b*k)
        integrated += (-1 if k % 2 else 1)*(term//(2*k+1))
        if term == 0:
            break
    require(term == 0)
    return UNIT//2 + (UNIT*c0.numerator*a*integrated)//(c0.denominator*b*DEN)


@cache
def ksample(j):
    return gaussian(j+GRID//2)-gaussian(j-GRID//2)


def combined(m, sign):
    den = 10**7
    coeff = {}
    for j, p in zip(range(-m, m+1), P[m, sign], strict=True):
        b = den*((j == 0)-(j == 1))
        coeff[GRID*j] = p
        coeff[GRID*j+GRID//2] = sign*(b-p)
    norm = Q(sum(map(abs, coeff.values())), den)
    start, end = min(coeff)-13*GRID, max(coeff)+13*GRID
    total = 0
    for j in range(start, end+1):
        value = sum(p*ksample(j-i) for i, p in coeff.items())
        total += (1 if j in (start, end) else 2)*abs(value)
    trap = Q(total, 2*GRID*UNIT*den)
    # ||K''||_1 ≤ 2/σ². Linear interpolation incurs ≤ h²||P''||_1/8.
    margin = norm*(Q(4*(end-start), GRID*UNIT) + Q(4, 9*GRID**2) + Q(1, 10**54))
    return (trap+margin)/2, norm


def exp_neg(a):
    term = result = Q(1)
    for k in range(1, 160):
        term *= -a/k
        result += term
    require(abs(term) < Q(1, 10**50))
    return result


def two_step():
    # Cauchy-Schwarz with weight (1+x²) for a Gaussian residual.
    s = Q(3, 4)
    r = {Q(-1, 2): 1, Q(1, 2): 1, -2: Q(".04"), -1: Q("-.37"),
         0: Q("-1.34"), 1: Q("-.37"), 2: Q(".04")}
    moment = sum(
        a*b*(1+s*s/2+(Q(x+y)/2)**2)*exp_neg((x-y)**2/(4*s*s))
        for x, a in r.items() for y, b in r.items()
    )
    root = Q(isqrt(round(pi0*10**80))+2, 10**40)
    square = root*(moment+Q(1, 10**45))/(2*s)
    require(0 < square < Q(".059")**2)
    return "0.059"


def joint_bounds():
    entries = {"two_step_upper": two_step()}
    for key in P:
        u, c = combined(*key)
        require(Q(".0357") < u < Q(".041"))
        entries["%d/%+d" % key] = {"upper_mean": decimal(u), "epsilon_factor": decimal(c)}
    return entries


if __name__ == "__main__":
    import json
    print(json.dumps(joint_bounds(), indent=2))
