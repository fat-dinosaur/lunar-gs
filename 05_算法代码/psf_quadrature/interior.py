"""Exact rational verification for INTERIOR.md. No rendering or data inputs."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, factorial, prod

J = tuple(range(-3, 5))
B = tuple(Q(i, 20000) for i in (1, 10, 40, 40, 40, 40, 10, 1))
OUT = (-5, -4, 5, 6)


def require(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def exp_bound(x, last):
    return sum(Q(x)**n/factorial(n) for n in range(last+1))


def faces():
    for roots in combinations(J, 5):
        a = [Q(1)]
        for r in roots:
            a = [x-r*y for x, y in zip([0]+a, a+[0])]
        test = [prod(j-r for r in roots) for j in J]
        if min(test) < 0 < max(test):
            continue
        sign = 1 if min(test) == 0 else -1
        yield ([sign*x for x in a], sign*sum(x*b for x, b in zip(test, B)))


def intervals(area):
    # phi(8) < exp(-32)/2. Lost moments include the normalizing division.
    require(exp_bound(32, 80) > 5*10**13, "Gaussian bound")
    t = Q(1, 10**14)*64/63
    a = Q(9, 16)
    require(a*16*t < Q(1, 10**12), "second moment")
    require(a*a*(3*16+2*8**3)*t < Q(1, 10**10), "fourth moment")
    box = Q(9, 20) if area else Q(0)
    for m2, m4 in product((a-Q(1, 10**12), a), (3*a*a-Q(1, 10**10), 3*a*a)):
        yield (1, 0, m2+box**2/3, 0, m4+2*m2*box**2+box**4/5, 0)


def margin(area):
    require(sum(B) < 1, "mass")
    all_faces = tuple(faces())
    require(len(all_faces) == 20, "number of facets")
    least = Q(100)
    for moments in intervals(area):
        for a, debit in all_faces:
            coeff = [sum(a[r]*comb(r, i)*moments[r-i] for r in range(i, 6))
                     for i in range(6)]
            coeff[0] -= debit
            for k in range(16):
                # Coefficients of p((k+t)/16) in powers of t.
                b = [sum(coeff[r]*comb(r, i)*k**(r-i)/16**r for r in range(i, 6))
                     for i in range(6)]
                # Power to Bernstein on this one interval.
                for j in range(6):
                    lower = sum(b[i]*comb(j, i)/comb(5, i) for i in range(j+1))
                    require(isinstance(lower, Q), "mixed arithmetic")
                    least = min(least, lower)
    require(least > 0, "unproved core margin")
    return least


def L(i, s):
    if s in J:
        return Q(i == s)
    if i not in range(-2, 4):
        return Q(0)
    return prod(Q(s-j, i-j) for j in range(-2, 4) if i != j)


def envelope():
    tail = [Q(z, 100000) for z in (100000, 68000, 21000, 3000, 200, 6)]
    for d, t in enumerate(tail):
        require(t*exp_bound(Q(d*d, 4)/Q(63, 100), 48) >= 1, "prior tail")
    lower = Q(9, 16)-Q(1, 10**12)
    normal = exp_bound(-Q(1, 4)/lower, 9)*(1-Q(1, 72)**4)**4
    require(normal > Q(3, 5), "prior normalization")
    require(Q(1, 2**20)*Q(5, 3) < Q(1, 750**2), "reserve")
    for s in OUT:
        for r in range(6):
            require(sum(L(i, s)*i**r for i in J) == s**r, "Lagrange identity")

    def R(s):
        return tail[max(0, -s, s-1)]/750
    slack = [b-sum(R(s)*abs(L(i, s)) for s in range(-5, 7)) for i, b in zip(J, B)]
    require(min(slack) > 0, "unproved envelope")
    return min(slack)


def run():
    return dict(envelope=envelope(), point=margin(False), area=margin(True))


if __name__ == "__main__":
    for title, number in run().items():
        print(title, number, float(number))
