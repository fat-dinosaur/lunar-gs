"""Finite diagnostics for R138. Uses only the standard library. No external files."""

from fractions import Fraction as F
from math import comb, isqrt


def verify(condition, message):
    if not condition:
        raise AssertionError(message)


def sign(n):
    return 1 if n % 2 == 0 else -1


def sqrt_bracket(x, scale=10**9):
    i = isqrt((x.numerator * scale**2) // x.denominator)
    low, high = F(i, scale), F(i+1, scale)
    verify(low**2 <= x < high**2, "root enclosure")
    return low, high


def bernstein_coeffs(p, i, length):
    """Polynomial in u over [i/length, (i+1)/length], converted to Bernstein form."""
    d = len(p) - 1
    shifted = [
        sum(F(comb(j, h)*i**(j-h), length**j) * p[j] for j in range(h, d+1))
        for h in range(d+1)
    ]
    return [
        sum(F(comb(b, h), comb(d, h))*shifted[h] for h in range(b+1))
        for b in range(d+1)
    ]


def finite(npieces=64):
    # Algebraic brackets for a=cos(pi/8), b=sin(pi/8).
    rl, rh = sqrt_bracket(F(2))
    al, ah = sqrt_bracket((2+rl)/4)[0], sqrt_bracket((2+rh)/4)[1]
    bl, bh = sqrt_bracket((2-rh)/4)[0], sqrt_bracket((2-rl)/4)[1]
    lower = 2*al - 1/(4*bl)
    verify(lower > F(1193, 1000), "printed N=4 bound")
    # Coefficientwise enclosures of the quintic on u>=0. Oddness handles u<0.
    bottom = [0, -1-2*ah-4*bh, 0, 8+4*al+4*bl, 0, -8]
    top = [0, -1-2*al-4*bl, 0, 8+4*ah+4*bh, 0, -8]
    extent = 0
    for i in range(npieces):
        for p in (bottom, top):
            b = bernstein_coeffs(p, i, npieces)
            for j in (0, 1):
                u = F(i+j, npieces)
                verify(b[j*(len(p)-1)] == sum(x*u**n for n, x in enumerate(p)),
                       "endpoint")
            extent = max(extent, *map(abs, b))
    verify(extent < F(102, 100), "global quintic bound")
    print("N4 pieces", npieces, "upper_ceil_1e6", -((-extent*10**6)//1),
          "printed_floor_1e6", (lower*10**6)//1)
    # Check a cruder rational separation that propagates to every N>=4.
    C, c = F(46, 25), F(33, 50)
    verify(2*al > C and 1/(4*bl) < c, "rational base")
    verify(1/(1+c) > F(3, 5) and (C-c)**2 > 1+(C-F(3, 5))**2/4, "all-N gap")


def grid():
    # Test the signs of the two residue families and the lower sum block by block.
    count = 0
    for N in range(2, 66):
        d = lambda n: sign(n+n//N)
        a = lambda n: d(n)*(1 if n >= 0 else -1)
        for n in range(-4*N, 4*N):
            j, s = divmod(n, N)
            verify(d(-n-1) == d(n) and a(-n-1) == -a(n), "reflection")
            verify(d(n+N) == sign(N+1)*d(n), "signed half-period")
            verify(sign(n)*sign(j)*a(n) == (1 if n>=0 else -1), "cos pole")
            if n >= 0:
                verify(F(2, 2*n+1) >= F(1, N*(j+1)), "block weight")
            verify(sign(j)*sign(N*j) == sign((N+1)*j), "sin pole")
            count += 1
        for J in (1, 2, 5):
            # Half-integer offsets collide exactly for odd N. Thirds never do.
            verify(((2*J+1)*N % 2 == 1) == bool(N % 2), "half-integer edge")
            verify((2*N*(3*J+1)) % 6 != 3, "one-third edge")
    print("grid_sites", count, "contour_cases", 3*64)


if __name__ == "__main__":
    finite()
    grid()
