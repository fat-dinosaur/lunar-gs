"""R066 integer identities and independent same-field diagnostics."""
import unittest
from math import comb
from fractions import Fraction as Q
from verify import mp, quad, parameters, transfer, positive


def G(t, z):
    return (1/mp.sinc(t*z)-1)/(2*t*t)


def coeff(w, u, w0, t, sign):
    # sign * [cos(w0)-cos(w)] / (2 z sinc(t z)), z=sign*u*w+u*w0
    # This expression does not divide by zero on either resonance.
    z = sign*u*w+u*w0
    return (mp.sin((w-sign*w0)/2)*mp.sinc((w+sign*w0)/2)
            / (2*u*mp.sinc(t*z)))


def same_case(B, R, t, diagonal):
    N = R+2
    u, w = (mp.mpf(4)/5, mp.mpf(3)/5) if diagonal else (mp.mpf(1), mp.mpf(0))
    ell = B/(4*mp.sqrt(N)) if diagonal else mp.mpf(0)
    p = mp.sqrt(B*B-ell*ell)
    b, c, r, _ = parameters(p)
    d = w*ell
    w0 = d/u
    # First form the unscaled real plane waves of the proposed physical field.
    waves = []
    for th, weight in quad(mp.dps):
        om = 2*mp.asin(mp.sqrt(b)*mp.sin(th/2))
        base = weight*mp.cos(N*th)*(1-mp.cos(th))
        H = transfer(om)*transfer(ell)
        if diagonal:
            for sign in (1, -1):
                m = base*coeff(om, u, w0, t, sign)/(mp.sin(om)*H)
                waves.append((sign*om, m))
        else:
            waves.append((om, base/(2*om*mp.sinc(t*om)*H)))
    assert all(mp.sqrt(x*x+ell*ell) <= B for x, _ in waves)
    # Independently apply the separable optical response and project both shifts.
    light = [(x, m*transfer(x)*transfer(ell), u*x+d) for x, m in waves]
    deriv = mp.fsum(m*z for _, m, z in light)
    # Every y sample is a linear combination of cos(ell*y) and sin(ell*y).
    # Test the two coefficients separately for every x. Use a trig recurrence.
    residual = [[mp.mpf(0), mp.mpf(0)] for _ in range(2*R+1)]
    for k, m, z in light:
        step = mp.exp(mp.j*k)
        first = m*mp.exp(mp.j*(-R*k+t*z))
        second = m*mp.exp(mp.j*(-R*k-t*z))
        for pair in residual:
            pair[0] += first.imag-second.imag
            pair[1] += first.real-second.real
            first *= step
            second *= step
    # Along an axis sin(ell*y) is identically zero. Its coefficient is unobserved.
    worst = max(abs(a)+(abs(b0) if ell else 0) for a, b0 in residual)
    if diagonal:
        lead = ((1+mp.cos(w0))/(b*mp.sqrt(c))
                * (G(t, u*mp.pi+d)-G(t, u*mp.pi-d))
                * mp.sqrt(mp.pi/N)*t*t*r**N)
    else:
        lead = (2*mp.sqrt(mp.pi*c)/b*mp.diff(lambda z: G(t, z), mp.pi)
                * t*t*r**N/N**mp.mpf("1.5"))
    return (-1)**N*deriv/lead, worst/abs(deriv)


class Review(unittest.TestCase):
    def setUp(self):
        ctx = mp.workdps(80)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_multiplier_with_oblique_projection(self):
        for t in (mp.mpf("0.49"), mp.mpf("1e-18")):
            for w in (mp.mpf("0"), mp.mpf("4.2"), mp.mpf("-0.6")):
                A, B = mp.mpc(5, -3), mp.mpc(-2, 1)
                q = 1/(2*mp.sinc(t*w))
                p = (1-mp.exp(-mp.j*t*w))*q/t
                U = A-B
                V = A*mp.exp(mp.j*t*w)-B*mp.exp(-mp.j*t*w)
                self.assertLess(abs(p*U+q*(V-U)/t-mp.j*w*A), mp.mpf("1e-58"))

    def test_basis_identities(self):
        s = Q(2, 7)
        T = [1, s]
        for n in range(2, 41):
            T.append(2*s*T[-1]-T[-2])
        E = [sum((-1)**j*comb(4, j)*T[n-2*j] for j in range(min(n//2, 4)+1))
             for n in range(len(T))]
        for n in range(len(T)):
            self.assertEqual(sum(comb(j+3, 3)*E[n-2*j] for j in range(n//2+1)), T[n])
            if n >= 8:
                self.assertEqual(E[n], 16*(1-s*s)**2*T[n-4])

    def test_mirror_upper_and_lower(self):
        for B in map(mp.mpf, ("0.35", "1.4", "2.9")):
            b, c, r, _ = parameters(B)
            for n in (3, 20, 500):
                beta = mp.beta(n, mp.mpf(1)/2)
                j = positive(B, n)
                self.assertTrue(mp.pi/b*r**n*beta < j < mp.pi/b*r**n*beta/mp.sqrt(c))

    def test_removable_lines(self):
        for u in (mp.mpf(1), mp.mpf("0.8")):
            for ref in map(mp.mpf, ("0.0", "0.11")):
                for sign in (-1, 1):
                    t = mp.mpf("0.49")
                    w = -sign*ref
                    middle = coeff(w, u, ref, t, sign)
                    for delta in map(mp.mpf, ("-1e-17", "1e-17")):
                        z = sign*u*delta
                        direct = sign*(mp.cos(ref)-mp.cos(w+delta))*t/(2*mp.sin(t*z))
                        self.assertLess(abs(middle-direct), mp.mpf("1e-16"))

    def test_common_scene_asymptotics_and_samples(self):
        for diag in (False, True):
            t = mp.mpf("0.21")
            errors = []
            for R in (10, 25, 48):
                ratio, sampling = same_case(mp.mpf("1.4"), R, t, diag)
                print("oblique" if diag else "axis", R, mp.nstr(ratio, 10), mp.nstr(sampling, 4))
                errors.append(abs(ratio-1))
                self.assertLess(sampling, mp.mpf("1e-26"))
            self.assertTrue(errors[-1] < errors[0] and errors[-1] < mp.mpf("0.08"))


if __name__ == "__main__":
    unittest.main()
