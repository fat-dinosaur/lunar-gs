"""R134 finite algebra checks. Standard library, no data input or file writes."""

from fractions import Fraction as F
from math import acos, comb, cos, factorial, prod


def require(test, what):
    if not test:
        raise ArithmeticError(what)


def witness(k, ell, extra=0):
    """Check the two kernel forms, positive blocks, odd reflection and tail bounds."""
    R = 8 * (k + 1) * ell + extra
    xs = [j * ell + F(1, 2) for j in range(1, k + 1)]
    lam = [F((-1)**i * comb(k - 1, i), 2**(k-1)) for i in range(k)]
    require(xs[-1] <= F(R, 8) and sum(map(abs, lam)) == 1, "nodes")
    for degree in range(k-1):
        require(sum(w * x**degree for w, x in zip(lam, xs)) == 0, "annihilation")
    c = factorial(k-1) * F(ell, 2)**(k-1)

    def kernel(n):
        p = c / prod(x - n for x in xs)
        require(p == sum(w / (x-n) for w, x in zip(lam, xs)), "residue sign")
        return p

    S = sum(F(2, 2*i+1) for i in range(ell))
    blocks = [(-1)**(i//ell) for i in range((k+1) * ell)]
    weighted = F(0)
    for j, (w, x) in enumerate(zip(lam, xs)):
        value = sum(v/(x-n) for n, v in enumerate(blocks, 1))
        require(abs(value - (-1)**j * 2*S) <= 2, "adjacent half-grid blocks")
        weighted += w * value
    direct, reflection, D, tail = [F(0)] * 4
    for n in range(1, R+33):
        pos, neg = kernel(n), kernel(-n)
        require(0 < neg <= F(ell, 2**(k-1)*(n+ell)**2), "reflection")
        if n <= R:
            D += abs(pos - neg)
            if n <= len(blocks):
                direct += blocks[n-1] * pos
                reflection -= blocks[n-1] * neg
        else:
            tail += abs(pos) + abs(neg)
            require(max(abs(pos), abs(neg)) <= c*F(8, 7*n)**k, "outside envelope")
    require(direct == weighted, "sum interchange")
    require(abs(reflection) <= F(1, 2**(k-1)), "odd reflection cost")
    require(D >= direct + reflection >= 2*S - 2 - F(1, 2**(k-1)), "odd bound")
    integral = 2 * c * F(8, 7)**k / ((k-1) * R**(k-1))
    E = F(16, 7*(k-1)*14**(k-1))
    require(tail <= integral <= E, "tail comparison")
    # pi < 22/7. Return a deliberately rounded-down lower bound, in millionths.
    return R, (D * 10**6) // (F(22, 7) + E)


def cheb(n, u, second=False):
    a, b = F(1), (2 if second else 1)*u
    for _ in range(n):
        a, b = b, 2*u*b-a
    return a


def polynomial_checks():
    """R=3. Both normalized Chebyshev-Lobatto grids are rational."""
    count = 0
    for a in (F(1, 2), F(3, 4), 1 - F(1, 2**61)):
        for u in (-F(1), -(1+a)/2, -a):
            for second in (False, True):
                xs = [a, 0, -a] if second else [a, a/2, -a/2, -a]
                m = len(xs) - 1
                w = [prod((u-y)/(x-y) for y in xs if x != y) for x in xs]
                require(sum(map(abs, w)) == abs(cheb(m, u/a)), "Lebesgue factor")
                require(all(1-u*u <= 1-x*x for x in xs), "sine quotient")
                for n in range(-3, 4):
                    def normalized(z):
                        if not second:
                            return cheb(abs(n), z)
                        sign = (n > 0) - (n < 0)
                        return sign * cheb(abs(n)-1, z, True) if n else F(0)

                    require(sum(t*normalized(x) for t, x in zip(w, xs))
                            == normalized(u), "sampling")
                    count += 1
    return count


def arc_checks():
    """UPPER.md. Verify the arc construction on monomials as exact power series."""
    q = 20  # m=2. Include extra degrees as an algebraic stress test.
    def mul(a, b):
        return [sum(a[j]*b[h-j] for j in range(h+1)) for h in range(q+1)]

    checks = 0
    log = [F(0)] + [F((-1)**(j-1), j) for j in range(1, q+1)]
    for t in (F(0), F(1, 512), F(1, 3), F(7)):
        # v = -ix/(256R), w = exp(v)-1. Omit the common (128i)^p.
        # The truncated H for X^p is (1+w)^(-a) log(1+w)^p, a=256t.
        a = 256*t
        coeff = [F(1)]
        for j in range(1, q+1):
            coeff.append(coeff[-1] * (-a-j+1)/j)
        for p in range(7):
            # Expand w^j, then apply exp(av). All frequencies take the minus sign.
            freq = [sum(comb(j, r)*(-1)**(j-r)*coeff[j] for j in range(r, q+1))
                    for r in range(q+1)]
            for n in range(q+1):
                moment = sum(u * (a+r)**n for r, u in enumerate(freq))
                require(moment == (factorial(p) if n == p else 0), "arc moment")
                checks += 1
            coeff = mul(coeff, log)
    return checks


if __name__ == "__main__":
    cases = [(k, ell, 0) for k in (2, 3, 5, 8) for ell in (1, 2, 5, 16)]
    cases.extend([(4, 7, 13), (9, 3, 79)])
    print("R k ell lower_millionths")
    for k, ell, offset in cases:
        r, lower = witness(k, ell, offset)
        print(r, k, ell, lower)
    print("witness_cases", len(cases))
    print("repair_equalities", polynomial_checks())
    print("arc_moments", arc_checks())
    # Floating-point illustration only, separate from all rational checks.
    delta = 2.0**-30
    print("binary64", "delta", delta.hex(), "acos_cos_delta", acos(cos(delta)).hex())
