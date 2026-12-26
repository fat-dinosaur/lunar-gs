"""E023. Outward rational bounds. Standard library only, frequencies are multiples of pi."""
from fractions import Fraction as Q
from functools import cache
import json
from math import ceil, factorial, isqrt

S = 10**23
BANDS = [Q(1, 2), Q(3, 4), Q(7, 8)]
RADII = (4, 8, 16, 32, 64, 128)


def need(ok):
    if not ok:
        raise ArithmeticError("E023 certificate failure")


def lo(x):
    return Q(x*S//1, S)


def hi(x):
    return -lo(-x)


def scientific(x, upper, places=5):
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    upper = upper if x > 0 else not upper
    x = abs(x)
    e = 0
    while x < 1:
        x *= 10
        e -= 1
    while x >= 10:
        x /= 10
        e += 1
    d = 10**places
    y = ceil(x*d) if upper else x*d//1
    if y == 10*d:
        y, e = d, e+1
    return f"{sign}{y//d}.{y%d:0{places}d}e{e:+d}"


def atan(n):
    return sum(Q((-1)**j, (2*j+1)*n**(2*j+1)) for j in range(30))


pi = 16*atan(5)-4*atan(239)
P, U = lo(pi-Q(1,10**37)), hi(pi+Q(1,10**37))


def alt(x, parity, upper):
    # sin, cos, exp(-x); odd final series index gives a lower bound.
    need(0 <= x <= 3)
    def term(j):
        k = j if parity == -1 else 2*j+parity
        return (-1)**j*x**k/factorial(k)
    result = sum(term(j) for j in range(41 if upper else 40))
    return hi(result) if upper else lo(result)


def sqrt_above(x):
    return Q(isqrt(x*S*S//1)+1, S)


def frequency(b):
    need(0 < b < 1)
    cos_lo = alt(U*b/2, 0, False)
    cos_hi = alt(P*b/2, 0, True)
    L_lo = lo(1-cos_hi**2)
    q_hi = hi((1-cos_lo)/(1+cos_lo))
    q_lo = lo((1-cos_hi)/(1+cos_hi))
    need(0 < q_lo < q_hi < 1)
    return cos_lo, L_lo, q_lo, q_hi


def rates(b, r, d=2):
    c, L, q0, q = frequency(b)
    sin_lo = alt(P*b/2, 1, False)
    W = (1+32/sin_lo*(1/(1-q)**2-1))/c
    T = 32*q**r*((r+1)-r*q)/(sin_lo*c*(1-q)**2)
    upper = 14*d*W**(d-1)*T
    n = r+2
    root = sqrt_above(1-L*Q(n-1, n))
    lower = ((1-root)/(1+root))**n/(10000*n*n)
    need(0 < lower < upper)
    return {"B_pi": str(b), "R": r, "q": [scientific(q0, False, 10), scientific(q, True, 10)],
            "lower": scientific(lower, False), "upper_d2": scientific(upper, True)}


@cache
def window(b, r):
    # One-dimensional full sum and missing sum upper bounds.
    a, eta = P*(1-b)/8, 3*P*(1-b)/4
    j0 = ceil(1/a)
    def total(start):
        j = max(start, j0)
        count = min(j, start+64)
        acc = sum(Q(2, 2*k-1) for k in range(start+1, count+1))
        while count < j:
            stop = min(j, 2*count)
            acc += Q(2*(stop-count), 2*count+1)
            count = stop
        return 2/P*(acc+1/(2*a*a*j*j))
    x = eta*(r+Q(1, 2))
    v = ch = S
    scaled = int(x*S)
    for k in range(1, ceil(x)+42):
        v = v*scaled**2//(S*S*(2*k-1)*(2*k))
        ch += v
    return hi(1+total(0)), hi(total(r)*S/ch)


@cache
def constants(b):
    # t = 1/4, h = 2/3, lambda = sin(B/3)^2.
    lam = hi(alt(U*b/3, 1, True)**2)
    C = hi(3*U/4/alt(3*P/8, 1, False))
    need(0 < lam < 1 and C < 3)
    return C, lam


def noise_row(b, r, d, e):
    c, tail = window(b, r)
    k, lam = constants(b)
    # Use the exact finite-sample shift inequality for one candidate.
    budget = e*(1+c**d)+d*c**(d-1)*tail/2
    best, count = min((k*(2*(2*e*c**d+d*c**(d-1)*window(b, r-ceil(Q(2*j, 3)))[1])
                          +lam**(j+1)), j) for j in range(3*r//2+1))
    amp_lo = alt(U**2/32, -1, False)/2
    amp_hi = alt(P**2/32, -1, True)/2
    diff = lo(amp_lo*alt(P/12, 1, False)*3/U)
    remaining = diff-2*budget
    left = max(Q(0), remaining/amp_hi)
    need(left < Q(1,4))
    return {"B_pi": str(b), "R": r, "d": d, "eps": str(e),
            "single_residual_upper": scientific(budget, True),
            "uniform_wrong_gap_lower": scientific(remaining, False),
            "sample_witness_positive_dx_lower": scientific(left, False),
            "directional_derivative_upper": scientific(best, True),
            "interior_filter_degree": count}


def report():
    need(alt(9*U**2/32, -1, False)*2/U > Q(1, 30))
    rates_table = [rates(b, r) for b in BANDS for r in RADII]
    rows = [noise_row(b, r, d, e) for b in BANDS for r in RADII for d in (1, 2)
            for e in (Q(1, 1024), Q(1, 2**28))]
    need(all(Q(row["uniform_wrong_gap_lower"]) > 0 for row in rows if row["R"] >= 32))
    return {"rates_t_1_4": rates_table, "noise_t_1_4": rows}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
