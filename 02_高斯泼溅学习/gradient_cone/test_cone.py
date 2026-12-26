"""Recompute the record and check against independent formulas, without external data."""
import json
from math import pi
from pathlib import Path
import unittest

import cone as c
from cone import np


class Direction(unittest.TestCase):
    def test_cone_and_cancellation(self):
        a = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        b = np.array([[2., -5., 0.], [5., 1., 0.], [0., 1., 8.]])
        self.assertTrue(c.cone_check(a, b)["reliable"])
        b[0, 2] = 1.
        self.assertFalse(c.cone_check(a, b)["reliable"])
        x = np.array([1., 0., -3.])
        self.assertLess((a @ x) @ (b @ x), 0.)
        self.assertFalse(c.cone_check(np.eye(2), np.diag([1., 0.]))["reliable"])

    def test_two_tones(self):
        for m in c.WINDOWS:
            r, a, b = c.two_tones(m)
            self.assertEqual(a.shape, (2, m))
            self.assertLess(max(r["frequencies"]), pi)
            self.assertLess(sum(abs(x) for x in r["object_coeff"]), .481)
            self.assertGreaterEqual(abs(a).min(), r["true_bound"])
            self.assertGreaterEqual(abs(b).min(), r["discrete_bound"])
            self.assertTrue((a*b < 0).all())
            self.assertLess(r["actual_step"], 0.)
            self.assertGreater(r["reference_step"], 0.)
            # Independent detector quadrature, with the whole translation differentiated.
            w = np.array(r["frequencies"])
            h = c.gaussian_pixel_integral(w)
            np.testing.assert_allclose(h, c.transfer(w), atol=2.e-14, rtol=0.)
            sky = np.arange(1-m//2, 1+m//2)
            v = (1+.1*c.gaussian_pixel_integral(pi/3)*np.cos(pi*np.arange(2)/3))/1.1
            phase = np.exp(1j*np.outer(sky, w))*(h*r["object_coeff"])
            np.testing.assert_allclose(np.outer(v, ((1j*w)*phase).sum(1)).imag,
                                       a, atol=1.e-13, rtol=0.)

    def test_matched_pixel_forward(self):
        for m in c.WINDOWS:
            r, a, b = c.matched_stencil(m)
            self.assertTrue((a*b < 0.).all())
            self.assertLess(max(r["frequencies"]), pi)
            self.assertGreater(np.min(abs(a))*(m/2)**2, .012)
            self.assertGreater(np.min(abs(b))*(m/2)**2, .04)
            self.assertLess(r["derivative_fd_max"], 5.e-10)
            self.assertLess(r["actual_step"], 0.)
            self.assertGreater(r["reference_step"], 0.)
            self.assertAlmostEqual(r["actual_step"], r["central_residual_dot"]/float(b @ b),
                                   delta=2.e-10)

    def test_same_samples(self):
        for pre in (True, False):
            r, values, a = c.eight_nodes(pre)
            self.assertLess(r["condition"], 350)
            self.assertLess(np.sum(abs(np.array(r["coefficients"])), axis=1).max(), .481)
            np.testing.assert_allclose(values[:, :, 0], values[:, :, 1], atol=1.e-14, rtol=0.)
            for j, sign in enumerate([1., -1.]):
                self.assertGreater(r["slope"][j], 7.e-4)
                np.testing.assert_allclose(a[:, :, j], sign*r["slope"][j], atol=1.e-14, rtol=0.)

    def test_edge_and_global_bound(self):
        for m in c.WINDOWS:
            r, a, b = c.boundary_signal(m)
            self.assertLess(r["cosine"], -.998)
            self.assertLess(r["actual_step"], 0.)
            self.assertTrue((a*b < 0.).all())
            self.assertGreater(r["normalized_min_true"], .049)
            self.assertGreater(r["normalized_min_discrete"], .030)
            self.assertGreater(r["norm_true"], .004)
            self.assertGreater(r["norm_discrete"], .016)
            self.assertLessEqual(c.edge_certificate(b)["lower"], float(a @ b))
            neg = c.periodic_counter(m)
            self.assertAlmostEqual(neg["cosine"], -1.)
            self.assertGreater(neg["min_abs_true"], .24)
            self.assertGreater(neg["min_abs_discrete"], .049)
            self.assertAlmostEqual(neg["linear_gain"], -8*pi/(3*np.sqrt(3)), delta=1.e-10)

    def test_certify_or_abstain(self):
        for m in c.WINDOWS:
            x = np.arange(m)
            b = .48*c.transfer(pi/2)*np.cos(x*pi/2)
            info = c.edge_certificate(b)
            self.assertLess(info["lower"], float((pi/2)*b @ b))
            self.assertEqual(info["certified"], m >= 32)
            damaged = b + .005*np.cos(.7*x)
            robust = c.edge_certificate(damaged, node_error=.005)
            self.assertLess(robust["lower"], float((pi/2)*b @ damaged))
            self.assertFalse(c.edge_certificate(c.two_tones(m)[2])["certified"])
        self.assertFalse(c.edge_certificate(np.zeros(6))["certified"])

    def test_rational_object_coefficients(self):
        from fractions import Fraction as F
        from math import factorial
        p = F(314159, 100000)
        for k, ref in enumerate([F(".7051"), F(".1601"), -F(".0180")]):
            approx = sum((-p*p/8)**r*(-1)**t*(k*p)**(2*t) /
                         (factorial(r)*factorial(2*t)*(2*r+2*t+1))
                         for r in range(17) for t in range(19))
            remainder = (p*p/8)**17/factorial(17)+2*(k*p)**38/factorial(38)
            self.assertLess(abs(approx-ref)+remainder+F(3, 100000), F(1, 10000))
        low, high = c.exact_half_interval([".2", ".2", ".8", ".8"], [1], ".001")
        true = .3*np.sqrt(2)*pi/2*c.transfer(pi/2)
        self.assertTrue(0 < low < true < high)
        lo, hi = c.exact_half_interval([".48", ".48", ".52", ".52"], [-1], ".001")
        self.assertTrue(lo < 0 < hi)
        for width in c.WINDOWS:
            entry, a, b = c.matched_stencil(width)
            xy = np.arange(-width//2, width//2+3)-.5
            f = .5+np.sin(np.outer(xy, entry["frequencies"])) @ entry["object_coeff"]
            lo, hi = c.exact_half_interval(f.tolist(), b.tolist(), "0.000000000001")
            self.assertTrue(lo < a @ b < 0 < hi)

    def test_rational_halo(self):
        from fractions import Fraction
        row = ["0.25", "0.5", "0.75", "0.5"]*33
        lower = c.exact_edge_bound(row[:130], "0.001")
        self.assertIsInstance(lower, Fraction)
        self.assertGreater(lower, 0)
        self.assertLess(lower, pi/2*64*.25**2)
        self.assertLess(c.exact_edge_bound(row[:6], "0.001"), 0)
        self.assertLess(c.exact_edge_bound(row[:130], ".25"), 0)

    def test_energy_extrema_by_independent_quadrature(self):
        # Construct both extremizers as spectra on a quadrature grid.
        nodes = np.arange(-2., 3.)
        xi, weight = np.polynomial.legendre.leggauss(128)
        w = pi/2*xi
        S = np.exp(1j*np.outer(nodes, w))*np.sqrt(weight/4)
        cases = c.energy_cases()
        self.assertEqual([r["verdict"] for r in cases], ["positive", "abstain", "negative"])
        for row in cases:
            d = 1j*w*row["b"]*np.sqrt(weight/4)
            center = np.linalg.lstsq(S, row["samples"], rcond=None)[0]
            free = d.conj()-np.linalg.lstsq(S, S @ d.conj(), rcond=None)[0]
            free /= np.linalg.norm(free)
            for sign, edge in ((-1, "lower"), (1, "upper")):
                t = np.sqrt(row["radius"]**2-np.linalg.norm(center)**2)
                spec = center+sign*t*free
                np.testing.assert_allclose(S @ spec, row["samples"], atol=4.e-10, rtol=0.)
                self.assertAlmostEqual(np.linalg.norm(spec), row["radius"], delta=1.e-10)
                self.assertAlmostEqual((d @ spec).real, row[edge], delta=4.e-10)
                self.assertLess(abs((d @ spec).imag), 1.e-10)
        with self.assertRaises(ValueError):
            c.energy_interval(nodes, cases[0]["samples"], [0], [1], pi/2, .8)

    def test_record(self):
        recorded = json.loads(Path(__file__).with_name("results.json").read_bytes())
        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k in a:
                    compare(a[k], b[k])
            elif isinstance(a, list):
                for x, y in zip(a, b, strict=True):
                    compare(x, y)
            elif isinstance(a, float):
                self.assertAlmostEqual(a, b, delta=2.e-10+2.e-6*abs(a))
            else:
                self.assertEqual(a, b)
        compare(c.record(), recorded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
