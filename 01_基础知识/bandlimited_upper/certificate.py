"""Sufficient exclusion of one candidate or an L1 ball. Integer/rational arithmetic."""
from functools import lru_cache
from itertools import product
from math import isqrt
from operator import index
from bounds import P, U, S, Q, alt, window

cache = lru_cache(maxsize=2048)


def rational(x):
    q = Q(x)
    return Q(index(q.numerator), index(q.denominator))


def cosh_sqrt(y, upper):
    # Positive series for cosh(sqrt(y)). Enclose all omitted terms by next times two.
    if y < 0:
        raise ValueError("negative squared argument")
    A = 10**42
    top = -((-y*A)//1) if upper else y*A//1
    L = isqrt(top//A)+10
    term = total = A
    for j in range(1, L+2):
        den = A*(2*j-1)*(2*j)
        term = (term*top+(den-1 if upper else 0))//den
        total += term
    return total+(term if upper else 0)


@cache
def sinc(x):
    # sinc(pi*x), folded to a nonnegative argument no larger than pi/2.
    x = abs(x)
    if not x:
        return Q(1), Q(1)
    m = x//1
    r = min(x-m, 1-(x-m))
    if r == 0:
        return Q(0), Q(0)
    a = max(Q(0), alt(P*r, 1, False)-(U-P)*r)/(U*x)
    b = (alt(P*r, 1, True)+(U-P)*r)/(P*x)
    return (-b, -a) if m%2 else (a, b)


@cache
def coefficient(z, band, r):
    if z == 0:
        return S, S
    a, b = sinc(z)
    if a == b == 0:
        return 0, 0
    j, k = sinc((1-band)*z/8)
    y = (3*(1-band)/4)**2
    rad = (r+Q(1,2))**2
    c = Q(cosh_sqrt(P*P*y*(rad-z*z), False), cosh_sqrt(U*U*y*rad, True))
    d = Q(cosh_sqrt(U*U*y*(rad-z*z), True), cosh_sqrt(P*P*y*rad, False))
    low, high = min(abs(j),abs(k))**2*c, max(abs(j),abs(k))**2*d
    values = (a*low, a*high, b*low, b*high)
    return min(values)*S//1, -((-max(values)*S)//1)


def certificate(patch, z, shift, band, r, eps=0, radius=0):
    """Use centered first-frame samples and one second-frame reading.

    patch[(i,)] or patch[(i,j)] spans [-r,r]^dimension. band = B/pi.
    Positive 'gap' excludes all displacements at L1 distance <= radius from shift.
    Values supplied as floats denote the represented number. Include the uncertainty
    of the inputs in eps, in units of the full radiance range.
    """
    h = tuple(map(rational, shift))
    b, eps, z, radius = map(rational, (band, eps, z, radius))
    d = len(h)
    r = index(r)
    if d not in (1, 2) or not 0 < b < 1 or r < 0 or eps < 0 or radius < 0:
        raise ValueError("band, dimension, radius or noise outside domain")
    if max(map(abs, h)) > Q(1, 2):
        raise ValueError("query center outside unit pixel")
    axis = range(-r, r+1)
    weights = [{i: coefficient(i-x,b,r) for i in axis} for x in h]
    low = high = Q(1,2)
    variability = 0
    for pos in product(axis, repeat=d):
        left, right = weights[0][pos[0]]
        if d == 2:
            l, u = weights[1][pos[1]]
            candidates = (left*l, left*u, right*l, right*u)
            left, right = min(candidates), max(candidates)
        val = rational(patch[pos])-Q(1,2)
        low += min(left*val, right*val)/S**d
        high += max(left*val, right*val)/S**d
        variability += max(abs(left), abs(right))
    c, tail = window(b,r)
    # K(0) < 1/2 for the specified Gaussian-box kernel.
    budget = eps*(1+Q(variability,S**d))+d*c**(d-1)*tail/2+radius/2
    return {"prediction": (low,high), "budget": budget, "gap": max(low-z,z-high)-budget}
