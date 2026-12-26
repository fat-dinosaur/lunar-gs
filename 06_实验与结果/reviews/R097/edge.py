"""R097. Exact rational bounds for the averaged stationary transition at c = 14/5."""
from fractions import Fraction as Q
from math import factorial, isqrt

C = Q(14, 5)
M, N = 112, 72
COS = [1, Q(1, 2), -Q(1, 2), -1, -Q(1, 2), Q(1, 2)]


def integral_bound():
    """Integrate t^(1/2) Re{exp(-t^3/3) exp(c exp(i pi/3) t)} on [0,4]."""
    a = [Q((-1) ** i, 3 ** i * factorial(i)) for i in range(M + 1)]
    b = [COS[j % 6] * C**j / factorial(j) for j in range(N + 1)]
    poly = [Q(0)] * (3 * M + N + 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            poly[3 * i + j] += u * v
    approx = sum(val * Q(16 * 4**k, 2 * k + 3) for k, val in enumerate(poly))
    da = Q(22 ** (M + 1), factorial(M + 1))
    db = Q(729 * 12 ** (N + 1), factorial(N + 1))
    trunc = 6 * (729 * da + (1 + da) * db)
    tail = Q(3, 8)**15 * (Q(4, 14) + Q(1, 196))
    return approx - trunc - tail, approx + trunc + tail


def atan_recip(n):
    """Odd partial index 11 is a lower bound, the next term gives an upper bound."""
    terms = [Q((-1)**j, n ** (2 * j + 1) * (2 * j + 1)) for j in range(13)]
    return sum(terms[:-1]), sum(terms)


def sqrt_pi():
    a, b = atan_recip(5)
    c, d = atan_recip(239)
    lo, hi = 16 * a - 4 * d, 16 * b - 4 * c
    scale = 10**14

    def down(x):
        return isqrt((x.numerator * scale**2) // x.denominator)

    return Q(down(lo), scale), Q(down(hi) + 1, scale)


def main():
    lo, hi = integral_bound()
    small, large = sqrt_pi()
    assert lo < hi < 0 and 0 < small < large
    left, right = lo / small, hi / large
    unit = 10**7
    assert Q(-10_989_171, unit) < left < right < Q(-10_989_168, unit)
    print("Certified: -1.0989171 < U(14/5) < -1.0989168")


if __name__ == "__main__":
    main()
