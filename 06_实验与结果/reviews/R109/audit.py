"""Synthetic identity checks only. Run with py312 -B -S. No experiment I/O."""

from cmath import exp, sqrt
from fractions import Fraction as Q
from math import acos, cos, fsum, isclose, pi, sin


def require(ok, what):
    if not ok:
        raise ArithmeticError(what)


def rational_checks():
    count = 0
    for h in (Q(1, 13), Q(3, 11), Q(1, 2), Q(8, 9)):
        q = (1 - h) / (1 + h)
        c_over_t = q / (1 - q * q)
        base = (1 - 2 * h + 3 * h**2) / (4 * h)
        require(base + c_over_t * (1 - 2 * q) == Q(1, 2), "increment")
        require(base - 2 * q * c_over_t == (h * h + 2 * h - 1) / (4 * h),
                "optimal norm")
        # At -q, M-1 = (1+z)/(50k(1-z)) to first order.
        require((1 - q * q) * 2 / (1 + q) ** 2 == 2 * h, "first jet")
        count += 3
    for n in (2, 3, 5, 16, 37):
        rho = Q(n - 1, n)
        for j in range(-n, n + 1):
            a = Q(sum(k - j in range(n) for k in range(n)), n)
            b = (-1 if j % 2 else 1) * a
            odd, even = (a - b) / (2 * rho), (a + b) / (2 * rho)
            require(odd == (a / rho if j % 2 else 0), "Fejer odd")
            require(even == (0 if j % 2 else a / rho), "Fejer even")
            if abs(j) == 1:
                require(odd == 1, "carrier factor")
            if not j:
                require(even == 1 / rho, "mean")
            count += 1
    return count


def tangent_checks():
    """Complex quadrature of (24) using (25), independent of the residue."""
    n = 2048
    errors = []
    for h in (0.125, 0.5, 0.875):
        q, b = (1 - h) / (1 + h), (1 - h * h)**0.5
        for a0, a1, a3 in [(-1, 0, 0), (1, 0, 0), (0.2, -0.7, 0.33)]:
            terms = []
            for j in range(n):
                z = exp((j + 0.5) * 2j * pi / n)
                field = a0 + a1 * z + a3 * z**3
                outer = pi**0.5 * b * h / 2 * (1 - z)**1.5 / sqrt(1 + z)
                carrier = outer * field * (1 + q * z) / (z + q)
                test = (2 * (1 - q)**2 * (1 - q**2) / (pi**0.5 * b * h)
                        * z * sqrt(1 - z*z) / ((1 + q*z)**3 * (z + q)))
                terms.append(test * carrier)
            value = complex(fsum(t.real for t in terms), fsum(t.imag for t in terms)) / n
            expected = (1 - q*q) * (a1 + 3*a3*q*q) - 2 * (a0 - a1*q - a3*q**3)
            errors.append(abs(value - expected))
    return errors


def reflection_checks():
    """R103 (4), including i=0, both parities and a non-negligible reflected tail."""
    n, q, beta = 2048, 0.77, 0.625
    pos = (0.3, -0.1, 0.25)

    def coeff(j):
        if j < 0:
            return beta * (-q)**(-j)
        return pos[j] if j < len(pos) else 0.0

    errors = []
    for r in (3, 4, 11, 20):
        angles = [(j + 0.5) * pi / n for j in range(n)]
        samples = []
        for t in angles:
            z = exp(1j * t)
            carrier = pos[0] + pos[1]*z + pos[2]*z*z - q*beta/(z + q)
            samples.append(2 * (-1)**r * r**0.5 * (z**r * carrier).real)
        for i in range(r + 4):
            raw = fsum(cos(i*t) * u for t, u in zip(angles, samples)) / n
            expected = (-1)**r * r**0.5 * (coeff(i-r) + coeff(-i-r))
            errors.append(abs(raw - expected))
    return errors


def spectrum_checks():
    """Finite sum (26) vs positive-frequency odd spectral pairing in (27)."""
    errors = []
    for r in (3, 4, 11, 20):
        # g(x) = sum weight*sin(freq*x), t a finite Laurent polynomial.
        modes = [(0.1, 0.4), (0.6, -0.21), (1.4, 0.37)]
        h = 0.5
        angles = [(a, w, acos((cos(a)-h*h)/(1-h*h))) for a, w in modes]
        poly = {-3: 0.4, 0: -0.21, r: 0.13, r + 2: 0.45, 2*r + 5: -0.08}

        def moment(j):
            return fsum(w * sin(a) * cos(j * theta) for a, w, theta in angles)

        lhs = fsum(moment(abs(r-k)) * c for k, c in poly.items())
        rhs = 0j
        for a, w, theta in angles:
            z = exp(1j * theta)
            test = sum(c * z**k for k, c in poly.items())
            f = 1j * sin(a) * test * z**(-r)
            rhs += w * f / (2j)
        errors.append(abs(lhs - 2 * rhs.real))
    return errors


def range_checks():
    """Both damped functionals (38). Use A = O*F/I and A = O*polynomial."""
    n = 4096
    errors = []
    for h in (0.125, 0.5, 0.875):
        q, b = (1 - h) / (1 + h), (1 - h * h)**0.5
        for tau in (0.2, 0.05, 0.02):
            rho = 1 - tau
            expected = ((1 + rho) * (1 + q) / (2 * (1 + rho * q)))**4
            mean, derivative = [], []
            for j in range(n):
                z = exp((j + 0.5) * 2j * pi / n)
                outer = pi**0.5 * b * h / 2 * (1 - z)**1.5 / sqrt(1 + z)
                inner = (z + q) / (1 + q*z)
                damping = (0.5*(1+rho)*(1-z)/(1-rho*z))**4
                require(abs(damping) <= 1.00000000000001, "damped boundary mass")
                test = (1 - q*q) / abs(1 + q*z)**2 * damping / outer
                mean.append(test * inner * (outer * (z-1) / inner))
                derivative.append(test * (outer * (1 + z*z)))
            errors.append(abs(sum(mean) / n - expected * (-q - 1)))
            errors.append(abs(sum(derivative) / n - expected * (1 + q*q)))
    return errors


if __name__ == "__main__":
    print("rational cases", rational_checks())
    for check in (tangent_checks, reflection_checks, spectrum_checks, range_checks):
        errors = check()
        require(all(isclose(e, 0, abs_tol=5e-12) for e in errors), check.__name__)
        print(check.__name__, len(errors), "max abs error", format(max(errors), ".3g"))
