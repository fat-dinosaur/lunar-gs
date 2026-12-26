"""Additional self-checks. The carrier test uses a separate midpoint rule."""
import unittest
from verify import mp, form, nodes, solve, moments
import numpy as np


def stationary_checks(R, size):
    B, t = 2.3, 0.4
    b = np.sin(B/2)
    ell = 2/b
    theta = 2*np.arcsin(np.sqrt((ell**2*b*b-1)/(b*b*(ell**2-1))))
    om0 = 2*np.arcsin(b*np.sin(theta/2))
    bend = b*np.cos(B/2)**2*np.sin(theta/2)/(2*np.cos(om0/2)**3)
    phi = theta-ell*om0
    u = np.pi*(np.arange(size)+0.5)/size
    om = 2*np.arcsin(b*np.sin(u/2))
    # e^(-it*omega)-1 divided by sin(t*omega) = -tan(t*omega/2)-i.
    def response(x):
        return (-np.tan(t*x/2)-1j)/(np.exp(-9*x*x/32)*np.sinc(x/(2*np.pi))*np.sin(x))
    high = np.zeros_like(u)
    for k, value in enumerate((1, -5, 10, -10, 5, -1)):
        high += value*np.cos((R+2*k)*u)
    raw = 2*np.sqrt(R)*np.mean(high*(response(om)*np.exp(-1j*ell*R*om)).real)
    gamma = (np.exp(1j*np.pi/4)*response(om0)*(1-np.exp(2j*theta))**5
             /np.sqrt(2*np.pi*ell*bend))
    pred = 2*(gamma*np.exp(1j*R*phi)).real
    return raw, abs(raw-pred)/(2*abs(gamma))


class TestConstant(unittest.TestCase):
    def setUp(self):
        ctx = mp.workdps(60)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_full_branch_hilbert(self):
        # Harmonic conjugate on the original angle, without using the comparison formula.
        B, t = mp.mpf("2.6"), mp.mpf("0.5")
        lam = solve(B, t, nodes(mp.dps))
        b, h, q = form(B, t)
        def u(x):
            w = 2*t*mp.asin(b*mp.sin(x/2))
            return 1/(mp.exp(-mp.j*w)-lam)
        for y in ("0.1", "0.7", "1.3", "2.5", "3.1"):
            y = mp.mpf(y)
            val = u(y)
            im = mp.sin(y)*mp.fsum(w*(u(x).real-val.real)/(mp.cos(x)-mp.cos(y))
                                   for x, w in nodes(mp.dps))
            self.assertTrue(0 < im < val.imag)

    def test_endpoint_dual(self):
        for t in (mp.mpf("0.5"), mp.mpf("0.07")):
            B = 2*mp.atan(1/t)
            b, h, q = form(B, t)
            self.assertLess(abs((1-q)/(1+q)-h), mp.mpf("1e-57"))
            for j in range(1, 100):
                y = mp.pi*j/200
                self.assertLess(mp.tan(t*mp.asin(b*mp.sin(y))), h*mp.tan(y))

    def test_continuity_across_transition(self):
        # Evaluate the equation at the lower endpoint of the interior interval.
        t = mp.mpf("0.5")
        B0 = 2*mp.atan(2)
        vals = []
        for step in ("0.08", "0.04", "0.02"):
            B = B0+mp.mpf(step)
            lam = solve(B, t, nodes(mp.dps))
            vals.append(lam)
        self.assertTrue(0 < vals[0] < vals[1] < vals[2] < 1)

    def test_lift_cluster(self):
        for n in (1, 2, 17, 600):
            weights = ((n+1)*(n+2)//2, -n*(n+2), n*(n+1)//2)
            for j in (0, 1, 2):
                self.assertEqual(sum(weights[k]*k**j for k in range(3)), (-n)**j)

    def test_carrier_factor(self):
        for r in (12, 24, 48, 80, 512, 2048, 8192):
            a, e = stationary_checks(r, 32*r+1024)
            b, _ = stationary_checks(r, 64*r+2048)
            print("R", r, "peak-relative pointwise discrepancy", round(float(e), 9))
            self.assertLess(abs(a-b), 2e-9)
        self.assertLess(e, 0.012)

    def test_notched_data(self):
        # Use the convolution of two uniform densities as a C^0 cutoff.
        B, R, sigma = mp.mpf("1.4"), 64, mp.mpf("0.8")
        L = mp.sin(B/2)**2
        ns = range(-R, R+1)
        u, v = mp.pi-3*sigma/2, sigma/2
        b = {n: mp.sinc(n*u)*mp.sinc(n*v) for n in ns}
        d = {n: -mp.sign(n)*(-1)**n*(1-abs(b[n]))-b[n] for n in ns}
        e = {n: d[n]+2*b[n] for n in ns}
        self.assertEqual((d[0], e[0]), (-1, 1))
        self.assertTrue(all(max(abs(d[n]), abs(e[n])) <= 1+mp.mpf("1e-55") for n in ns))
        angle = mp.acosh((mp.cos(sigma)+1-L)/L)
        series = moments(b, R, L)
        for k, (a, z) in enumerate(series):
            self.assertLess(abs(z), mp.mpf("1e-51"))
            self.assertLessEqual(abs(a), mp.cosh(k*angle)+mp.mpf("1e-51"))
        damped = abs(series[-1][0])*mp.tan(B/4)**(2*R)
        print("normalized top notched moment", mp.nstr(damped, 8))
        self.assertLess(damped, mp.mpf("1e-7"))

    def test_exponential_obstruction(self):
        # Difference of two plane-wave shifts. Compare (5) before taking limits
        # by integrating the cubic spline and by a Laurent sum, including phase.
        B, delta, R = mp.mpf("1.4"), mp.mpf("0.16"), 24
        L = mp.sin(B/2)**2
        ns = range(-R, R+1)
        psi = {n: (1+n)*mp.sinc(n*delta/4)**4 for n in ns}
        self.assertTrue(all(n*psi[n] >= 0 and abs(n*psi[n]) <= 32/delta**2 for n in ns))
        angle = mp.mpf("1.13")
        t = mp.exp(-3*R)
        def sample(n):
            return psi[n]*mp.exp(mp.j*n*angle)*2j*mp.sin(t*angle)
        dc = moments({n: int(n == 0) for n in ns}, R, L)[-1][0]
        value = moments({n: sample(n) for n in ns}, R, L)[-1][0]/dc
        def weighted(x):
            w = mp.fsum((-1)**k*mp.binomial(4, k)*max(x-k, 0)**3/6 for k in range(5))
            y = angle-(x-2)*delta/2
            s = (mp.cos(y)-1+L)/L
            deriv = -mp.sin(y)*R*mp.chebyu(R-1, s)/L
            return w*(mp.chebyt(R, s)-mp.j*deriv)
        direct = 2j*mp.sin(t*angle)*mp.quad(weighted, [0, 1, 2, 3, 4])/dc
        print("narrow kernel relative error", mp.nstr(abs(value/direct-1), 8))
        self.assertLess(abs(value/direct-1), mp.mpf("1e-32"))

    def test_step_limit(self):
        t = mp.mpf("0.5")
        c = mp.pi+mp.quad(lambda x: x/mp.tan(t*x), [0, mp.pi])/mp.pi
        self.assertLess(abs(c-mp.pi-2*mp.log(2)), mp.mpf("1e-54"))


if __name__ == "__main__":
    unittest.main()
