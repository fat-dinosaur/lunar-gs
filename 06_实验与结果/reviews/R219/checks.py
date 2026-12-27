"""Independent point checks plus rejection with arbitrary separate exposures."""
from math import exp
from fractions import Fraction
from certificate import I, S, at, need, shift, gain, sixth_floor, tu
import test219 as grid


def difference(x, y, sign):
    f, r = at(I(x), I(y), True, shift*sign)
    return (r[2]-f[2])-(r[0]-f[0])


def main():
    # Same pair of scenes at both points. Even changing all gains cannot fix it.
    for sign in [1, -1]:
        west = difference("-23.75", "-14.75", sign)
        east = difference("36", "-11.5", sign)
        bound = (west-east)/2
        need(bound.a > I(".04067").b, "exposure")
        print("original m31, sign", sign, west.fmt(), east.fmt(), bound.fmt())

    need(tu.a <= grid.h*S <= tu.b, "light")
    for x, y in [(0, 0), (0, 22.75), (33.25, -2.75), (-33.25, -2.75),
                 (24, -43.75), (-72, 72), (72, -72), (64, 64)]:
        f, r = at(I(str(x)), I(str(y)))
        u = grid.values(x, y, -.3, grid.sixth)
        for j in (0, 1, 2):
            exact = r[j]-f[j]
            approx = u[j]-grid.sixth(x, y)
            need(exact.a-10 <= approx*S <= exact.b+10, (x, y, j))
        r[2] += gain
        m = [z-t for z, t in zip(r, f)]
        if x == 33.25:
            need((m[1]-m[2]).a > I(".03978").b or
                 (m[0]-m[2]).a > I(".03978").b, "sharpness")
    for t in [1, 19, S, 100*S]:
        for step in (-1, 0, 1):
            n = t**6+step
            a = sixth_floor(n)
            need(a**6 <= n < (a+1)**6, "sixth root")
    # Exact rational margin for the material ratio, exponential series tail.
    f = Fraction(1)
    value = f
    for k in range(1, 21):
        f *= Fraction(169, 100*k)
        value += f
    need(value+f < Fraction(11, 2), "contrast")
    print("PASS, upper ratio < 5.5", exp(1.69))


if __name__ == "__main__":
    main()
