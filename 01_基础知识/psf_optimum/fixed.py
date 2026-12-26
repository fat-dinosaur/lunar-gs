"""Scaled-integer values of the Gaussian, unit/half-unit integrals and matrix operations."""
from fractions import Fraction
from functools import lru_cache
from math import isqrt

S = 10**30
WORK = 10**130


def need(condition):
    if not condition:
        raise ArithmeticError("certificate condition failed")


def atan_reciprocal(j):
    # 120 terms, alternating remainder smaller than 5^-241.
    return sum(Fraction((-1)**k, (2*k+1)*j**(2*k+1)) for k in range(120))


PI = 16*atan_reciprocal(5) - 4*atan_reciprocal(239)
C = isqrt(10**120 // (2*PI))
need(3 < PI < 4)
term = total = Fraction(1)
for index in range(1, 257):
    term *= Fraction(128, index)
    total += term
need(total > 10**55 and 2*total < 10**56)


@lru_cache(maxsize=20000)
def normal(x):
    """Φ(x/σ), φ(x/σ) scaled by S. Input x is scaled by S as well."""
    if x < 0:
        cdf, pdf = normal(-x)
        return S-cdf, pdf
    if x >= 12*S:
        return S, 0
    a, b = 4*x, 3*S
    num, den = a*a, 2*b*b
    term = density = integral = WORK
    for k in range(1, 1025):
        term = term*num//(den*k)
        sign = -1 if k % 2 else 1
        density += sign*term
        integral += sign*(term//(2*k+1))
        if term == 0:
            break
    need(term == 0)
    return (S//2 + (S*C*a*integral)//(b*10**60*WORK),
            (S*C*density)//(10**60*WORK))


@lru_cache(maxsize=20000)
def basis(x, width):
    """K, K', and cumulative integral for a box of width 1 or 1/2 (unnormalized)."""
    need(width in (S, S//2))
    if abs(x) >= 13*S:
        return 0, 0, width if x > 0 else 0
    left, right = x-width//2, x+width//2
    a, b = normal(left)
    c, d = normal(right)
    return c-a, (4*(d-b))//3, (right*c-left*a)//S + (3*(d-b))//4


def dot(row, vector):
    return sum(a*b for a, b in zip(row, vector, strict=True))


def inverse(matrix):
    """An integer candidate for S times the inverse of (matrix/S). Audited separately."""
    n = len(matrix)
    rows = [row+[S*int(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(rows[j][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        scale = rows[i][i]
        need(scale != 0)
        base = [v*S//scale for v in rows[i]]
        for j, row in enumerate(rows):
            if j != i:
                rows[j] = [a-row[i]*b//S for a, b in zip(row, base, strict=True)]
        rows[i] = base
    return [row[n:] for row in rows]


def candidate_inverse_check(matrix, approx):
    cols = list(zip(*matrix, strict=True))
    return max(sum(abs(S*S*int(i == j)-dot(row, col)) for j, col in enumerate(cols))
               for i, row in enumerate(approx))


def endpoint(value, upper=False, digits=16):
    den = 10**digits
    scaled = -((-value*den)//S) if upper else value*den//S
    return f"{'-' if scaled < 0 else ''}{abs(scaled)//den}.{abs(scaled)%den:0{digits}d}"


def interval(value, error):
    return [endpoint(value-error), endpoint(value+error, True)]
