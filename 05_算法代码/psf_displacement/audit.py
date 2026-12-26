"""Independent fixed-point audit of the entire production kernel table.

The proof generator uses exponential recurrences and Simpson cells. Here we
integrate a polynomial for the Gaussian primitive directly, without either.
"""
from fractions import Fraction
from math import factorial
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psf_displacement.proof import D, S, kernel


def audit(table):
    if (D, S) != (2048, 1 << 30) or len(table) != 17*D+1:
        raise ValueError("wrong proof version or table extent")
    bits, order = 192, 256
    # Uniform exp Taylor remainder, using 8*(8**2)/9 < 57.
    if 57**(order+1)*(1 << 100) >= factorial(order+1):
        raise ArithmeticError("Taylor remainder")
    scale, base = 1 << bits, 9*D*D
    q = [0]
    for k in range(1, 8*D+1):
        num = -8*k*k
        term = integral = scale
        for j in range(1, order+1):
            term = (term*num)//(base*j)
            integral += term//(2*j+1)
        q.append(k*integral)

    def primitive(x):
        y = q[min(abs(x), 8*D)]
        return y if x >= 0 else -y

    den = 2*q[-1]
    if den <= scale*D:
        raise ArithmeticError("normalizer")
    # The normalized analytic oracle is within 2^-54 of the full real K.
    biggest = 0
    for k in range(-17*D//2, 17*D//2+1):
        num = primitive(k+D//2)-primitive(k-D//2)
        error = abs(int(table[k+17*D//2])*den-S*num)
        biggest = max(biggest, error)
    if biggest*(1 << 54)+S*den >= den*(1 << 54):
        raise AssertionError("kernel discrepancy exceeds the production allowance")
    return Fraction(biggest, S*den)+Fraction(1, 1 << 54)


if __name__ == "__main__":
    table = kernel()
    print("nodes", len(table), "max certified error below", float(audit(table))+1.e-22)
