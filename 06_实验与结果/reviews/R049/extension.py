"""Additional exact constants and illustrative checks of the all-integer extensions."""
import cmath
from math import factorial, pi, exp, sin
from fractions import Fraction as Q
from rational import PI_LO, SIGMA


def sinc(t):
    return sin(t)/t if t != 0 else 1.


def square(x):
    # Three terms already have very small tails for the chosen PSF.
    return 8/pi**2 * sum(exp(-9*pi*pi*k*k/32)*cmath.cos(k*pi*x).real/k**2
                         for k in (1,3,5))


def symbol_bound(a, t):
    # Two alias columns only. Negative frequencies follow by conjugation.
    def column(u):
        gauss = exp(-.5*float(SIGMA)**2*u*u)
        return tuple(gauss * width*sinc(width*u/2)*cmath.exp(-1j*mid*u)
                     for width,mid in ((a,(a-1)/2),(1-a,a/2)))
    p,q = column(t),column(t-2*pi)
    lower = 4/pi**2*a*(1-a)*exp(-2*pi*pi*float(SIGMA)**2)
    return abs(p[0]*q[1]-p[1]*q[0])/lower


def main():
    e_lo = sum(Q(1,factorial(i)) for i in range(15))
    # Bound the odd harmonics for all phases and positive displacements.
    assert 9*PI_LO**2/32 > Q(5,2)
    assert 3/e_lo**20/(1-2/e_lo**40) < Q(1,10**8)
    # Adjacent edge gap that rules out all nonzero translations for y=z.
    assert 1/(2*PI_LO*e_lo*(2*SIGMA**2)**2) < Q(".216")**2
    assert Q(".9")*(1-Q(9,32))*2*(Q(1,2)-Q(1,48))**2 > Q(".29")
    count = 0
    for k in range(-50,51):
        d = k/100
        same = square(.25)/square(d/2)
        assert 0 < same <= 1. + 1.e-14
        for x in (0,d):
            assert abs(same*square(x-d/2)-square(.25)) < 1.e-14
        if abs(k) >= 40:
            opposite = square(.3)/square((1-abs(d))/2)
            assert 0 < opposite <= 1. + 1.e-14
            for x,flip in ((0,1),(d,-1)):
                u = x-d/2+(.5 if d>0 else -.5)
                assert abs(opposite*square(u)-flip*square(.3)) < 1.e-14
        r = cmath.exp(2j*pi*d)
        for z in (1,r):
            assert abs(z*z-(1+r)*z+r) < 1.e-14
        count += 1
    print("exact tail, d=0 separation, displacement checks", count)
    vals = [symbol_bound(k/100, pi*j/100) for k in range(1,51) for j in range(101)]
    assert min(vals) >= 1.
    print("two-column checks",len(vals),"minimum ratio", f"{min(vals):.10g}")


if __name__ == "__main__":
    main()
