"""Rational tests of both finite-moment repairs, with artificial signed samples."""
from fractions import Fraction as Q
from math import comb


def require(ok):
    if not ok:
        raise ArithmeticError("rational check failed")


def zeros(n):
    return [Q(0)]*n


def moments(samples, h):
    # Form sin(x) T_j(s(x)) directly on the original x-axis.
    n = len(samples)
    v, old, out = [Q(1)]+zeros(n-1), zeros(n), []
    for j in range(n):
        out.append(sum(a*b for a, b in zip(v, samples, strict=True)))
        nxt = [(a+b-2*h*h*c)/(1-h*h) for a, b, c in
               zip([Q(0)]+v[:-1], v[1:]+[Q(0)], v, strict=True)]
        old, v = v, [a/2 if j == 0 else a-b for a, b in zip(nxt, old, strict=True)]
    return out


def restore(u, h):
    # Independent inverse via U_{n-1}(h^2+(1-h^2)cos(theta)).
    n = len(u)
    v, old, out = [Q(1)]+zeros(n-1), zeros(n), []
    for _ in range(n):
        out.append(sum(a*b for a, b in zip(v, u, strict=True)))
        nxt = [2*h*h*a-b for a, b in zip(v, old, strict=True)]
        for j in range(n):
            for k in (abs(j-1), j+1):
                if k < n:
                    nxt[k] += (1-h*h)*v[j]
        old, v = v, nxt
    return out


def hermite(u, q, beta):
    # Test carrier A = -q beta * M(z) / ((z+q) M(-q)), M = (1-z^2)^6.
    # Its Laurent pole has the prescribed residue. This is a jet and
    # interpolation test, not the extremal analytic multiplier.
    n = len(u)
    neg = {j-n: (-1)**n*x/(1 if j else 2) for j, x in enumerate(u)}
    p = zeros(12)
    for k in range(1, n+1):
        # z^(-k) = z^(k mod 2) (1-(1-z^2))^(-ceil(k/2)).
        a = (k+1)//2
        for i in range(6):
            for j in range(i+1):
                p[2*j+k%2] += neg[-k]*comb(a+i-1, i)*comb(i, j)*(-1)**j
    # Add the jets of q beta/(z+q) by exact polynomial division.
    num = zeros(13)
    num[0] = q*beta
    for j in range(7):
        num[2*j] -= q*beta*(-1)**j*comb(6, j)/(1-q*q)**6
    regular = zeros(12)
    for j in range(11, -1, -1):
        regular[j] = num[j+1]
        num[j] -= q*regular[j]
    require(num[0] == 0)
    correction = [a+b for a, b in zip(p, regular, strict=True)]
    a = neg | {j: regular[j]-correction[j] for j in range(12)}
    for endpoint in (-1, 1):
        derivative = a
        for _ in range(6):
            require(sum(v*Q(endpoint)**j for j, v in derivative.items()) == 0)
            derivative = {j-1: j*v for j, v in derivative.items() if j}
    return [(-1)**n*(a.get(k-n, 0)+a.get(-k-n, 0)) for k in range(n)]


def reflected(u, q, beta):
    # Raw negative modes include the reflected a_{-R-k} also at k=0.
    n = len(u)
    raw = [(-1)**n*beta*((-q)**(n-k)+(-q)**(n+k)) for k in range(n)]
    missing = [v-z for v, z in zip(u, raw, strict=True)]
    modes = {}
    for j in range(n):
        prefix = missing[0]+2*sum(missing[1:j+1])
        modes[j], modes[2*n+1-j] = prefix, -prefix
    repaired = [modes[0]] + [(modes[j]-modes[j-1])/2 for j in range(1, n)]
    require(raw[0] != (-1)**n*beta*(-q)**n)
    return [x+y for x, y in zip(raw, repaired, strict=True)]


def audit():
    cases = 0
    for q in (Q(1, 5), Q(2, 3)):
        h = (1-q)/(1+q)
        for n in (7, 8, 31, 32):
            for side in (-1, 1):
                samples = [side*(-1)**i*n*q**n*Q(3 if i % 3 < 2 else -2, 4) for i in range(n)]
                u = moments(samples, h)
                for repair in (hermite, reflected):
                    fixed = repair(u, q, side*Q(3, 7))
                    require(fixed == u and restore(fixed, h) == samples)
                    cases += 1
    return cases


if __name__ == "__main__":
    print(audit())
