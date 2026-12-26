"""Pure synthetic checks of finite identities only. Standard library, no I/O."""

from cmath import exp, sqrt
from fractions import Fraction as Q
from math import asin, fsum, pi, sin


def check(condition, label):
    if not condition:
        raise ArithmeticError(label)


def shifted_path():
    """Real parts of the two exponents at s=a+it and z=-(u+it)^2."""
    cases = 0
    for a in map(Q, ("1/17", "1/3", "1", "80")):
        for u in (Q(0), a/3, a, 3*a, Q(300)):
            for t in map(Q, ("-1000", "-1/7", "0", "2/7", "90")):
                exponent = (-(a**3 - 3*a*t*t)/3
                            + a*(u*u - t*t) - 2*u*t*t
                            - 2*(u**3 - 3*u*t*t)/3)
                check(exponent == -(a+2*u)*(u-a)**2/3, "path exponent")
                cases += 1
    return cases


def exact_moments():
    """Test Hermite jets and the zero-mode doubling for both window parities."""
    cases = 0
    for r in (1, 2, 3, 4, 7, 12, 31, 52):
        # Remove the shared (-1)^R sqrt(R) factor.
        wanted = [Q((-1)**n * (n*n + r + 1), n + 7) for n in range(r)]
        series = {j-r: v if j else v/2 for j, v in enumerate(wanted)}

        def jet(x, order):
            return sum((n if order else 1) * v * x**(n-order)
                       for n, v in series.items())

        ep, em = jet(Q(1), 0), jet(Q(-1), 0)
        dp, dm = jet(Q(1), 1), jet(Q(-1), 1)
        quadratic = (dp-dm)/4
        cubic = (dp+dm-ep+em)/4
        coeff = ((ep+em)/2-quadratic, (ep-em)/2-cubic, quadratic, cubic)
        series.update({n: -v for n, v in enumerate(coeff)})
        for x in (Q(-1), Q(1)):
            for order in (0, 1):
                check(jet(x, order) == 0, "jet")
                cases += 1
        for j, v in enumerate(wanted):
            actual = series.get(j-r, 0) + series.get(-j-r, 0)
            check(v == actual, "reflected correction")
            cases += 1
    return cases


def fold_checks():
    """Auxiliary rational B1 with nonzero B1(0). Tests do not assume admissibility."""
    errors = []
    for h in (0.25, 0.61, 0.94):
        b, q = (1-h*h)**0.5, (1-h)/(1+h)
        for r in (5, 64, 8192):
            k = (r*h*h/8)**(1/3)
            delta = r**-0.5

            def amplitude(theta):
                z = exp(1j*theta)
                s = (1-z)/(1+z)
                omega = 2*asin(b*sin(theta/2))
                o = pi**0.5 * b*h/2 * (1-z)**1.5 / sqrt(1+z)
                direct = o / sqrt(2*k*s)
                simplified = pi**0.5 * b*h*(1-z)/(2*(2*k)**0.5)
                errors.append(abs(direct-simplified)/abs(simplified))
                aux = 1/(1+2*k*s)
                a = -direct * aux * (1+q*z) / ((z+q)*(1+delta*s)**6 * sin(omega))
                return omega, a

            for t in (0.001, 0.13, 0.73):
                theta = t/k
                wp, ap = amplitude(theta)
                wm, am = amplitude(-theta)
                errors.append(abs(ap.conjugate()+am))
                x = (r + 0.8*k)/b
                for sign in (-1, 1):
                    bp, bm = (ap, am) if sign > 0 else (ap.conjugate(), am.conjugate())
                    plus = exp(1j*(x*wp+sign*r*theta))*bp
                    minus = exp(1j*(x*wm-sign*r*theta))*bm
                    errors.append(abs((plus+minus)/(2j)-plus.imag))
    return errors


def reflection_checks():
    """Half-circle midpoint rule versus Laurent residues before correction."""
    q, beta, n = 0.79, 0.7, 1024
    errors = []
    for r in (1, 2, 7, 12, 31):
        theta = [(j + 0.5)*pi/n for j in range(n)]
        series = []
        for angle in theta:
            z = exp(1j*angle)
            field = -beta*q/(z+q) + 0.33*z - 0.2 + z*z
            series.append((z**r*field).real)
        for j in range(r):
            ans = 2*(-1)**r*fsum(a * exp(1j*j*t).real
                                  for a, t in zip(series, theta))/n
            target = (-1)**j*beta*q**(r-j)*(1+q**(2*j))
            errors.append(abs(ans-target))
    return errors


if __name__ == "__main__":
    print("exact: shift", shifted_path(), "correction", exact_moments())
    for test in (fold_checks, reflection_checks):
        errors = test()
        check(max(errors) < 1e-11, test.__name__)
        print(test.__name__, "cases", len(errors), "largest error", format(max(errors), ".3g"))
