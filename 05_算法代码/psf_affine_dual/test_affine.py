"""Artificial tests only. No generator, files, solver status or labelled cases needed."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import json
import unittest

import numpy as np
from scipy.special import ndtr
from psf_displacement.audit import audit
from psf_displacement.proof import MASS, S, kernel
from . import certify, interval, safe_step, verify
from .proof import (DIFF, FULL, INFLATE, correction, gain_interval, observations, separator)


def sine(m, d, g, b, eps):
    i = np.arange(-m, m+1)
    # Underlying f = .51 + .30 sin(x). Unit box times Gaussian transfer.
    def a(x):
        return .51+.30*np.sin(x)*np.exp(-.75**2/2)*np.sinc(.5/np.pi)
    return a(i), g*a(i+d)+b, eps


class Affine(unittest.TestCase):
    def test_extreme_points_independent(self):
        y = [F(1, 9), F(7, 11)]+[0]*7
        z = [F(-1, 32), F(11, 10)]+[0]*7
        v, e = observations(y, z, F(1, 128))
        for p, q in (((-1, 3), (1, -7)), ((2, 4), (-2, 2)),
                     ((3, -2), (5, 1)), ((1, 0), (0, 0))):
            c = list(p)+[0]*7+list(q)+[0]*7
            checks = []
            for g, b, *noise in product((F(3, 4), F(5, 4)), (-F(1, 8), F(1, 8)),
                                        *[(-e, e)]*4):
                checks.append(sum(p[j]*(y[j]-noise[j])+q[j]*(z[j]-b-noise[j+2])/g
                                  for j in range(2)))
            naive = sum(k*x for k, x in zip(c, v))-e*sum(map(abs, c))
            self.assertEqual(naive+correction(v, e, c, FULL), min(checks))
            if sum(q) == 0:
                self.assertEqual(correction(v, e, c, FULL), correction(v, e, c, DIFF))
            else:
                with self.assertRaises(ValueError):
                    separator(v, e, c, DIFF)

    def test_noise_bound_and_ambiguous_constant(self):
        for e in (2**-10, 2**-28):
            offset = e*np.array([1, -1, 1, -1, 1, -1, 1, -1, 1])
            for g, b, a in ((1.25, .125, 1.), (.75, -.125, 0.), (.875, .03125, .5)):
                y = a+offset
                z = g*a+b-offset
                c = certify(y, z, e)
                self.assertEqual(verify(y, z, e, c), (-.5, .5))
                self.assertEqual(c["status"], "unknown")
                self.assertTrue(c["gain"][0] <= g <= c["gain"][1])

    def test_analytic_hulls_and_step(self):
        for m, g, b, d, e in ((4, .97, .05, -.5, 2**-10), (8, .75, .125, .125, 2**-10),
                              (4, 1.25, -.125, .5, 2**-28), (8, 1., 0., 0., 2**-28)):
            args = sine(m, d, g, b, e)
            c = certify(*args)
            lo, hi = verify(*args, json.loads(json.dumps(c, allow_nan=False)))
            self.assertTrue(c["inflated"][0] <= lo <= d <= hi <= c["inflated"][1])
            self.assertTrue(c["gain"][0] <= g <= c["gain"][1])
            self.assertEqual(certify(*args, mode=INFLATE)["interval"], c["inflated"])
            diff = certify(*args, mode=DIFF)
            a, h = verify(*args, diff)
            self.assertLessEqual(a, d)
            self.assertGreaterEqual(h, d)
            for pos, target in product((-.5, .0, .5), (-.75, -.125, .25, .75)):
                updated = safe_step(pos, target, (lo, hi))
                self.assertLessEqual(abs(updated-d), abs(pos-d))
                self.assertLessEqual(abs(updated-pos), abs(target-pos))

    def test_uncropped_step(self):
        def convolved(x):
            def primitive(x):
                return x*ndtr(x/.75)+.75*np.exp(-.5*(x/.75)**2)/np.sqrt(2*np.pi)
            return primitive(x+.5)-primitive(x-.5)
        i, d = np.arange(-8., 9.), -.237
        eps = 2**-28
        y = convolved(i)
        for g, b in ((1.25, .125), (.875, -.125)):
            z = g*convolved(i+d)+b
            self.assertTrue((z > 1).any() or (z < 0).any())
            lo, hi = interval(y, z, eps)
            self.assertTrue(lo <= d <= hi < 0)

    def test_gain_and_strictness(self):
        v, e = observations([0, 1]+[0]*7, [-.125, .625]+[-.125]*7, 0)
        self.assertEqual(gain_interval(v, e, [0., 0.]), [.75, .75])
        p = separator(v, e, [MASS]+[0]*17, FULL)
        p.allowance = p.support(0)
        self.assertFalse(p.proves(0, 0))
        self.assertGreater(p.support(0), 0)
        self.assertLess(p.support(0), 2**63)

    def test_tampering(self):
        args = sine(4, .21, .88, .07, 2**-10)
        base = certify(*args)
        self.assertEqual(base, certify(*args))
        self.assertGreater(len(base["cuts"]), 1)
        for variant in ("gap", "order", "mass", "bool", "interval", "gain", "version",
                        "tag", "strict", "large", "extra"):
            cert = deepcopy(base)
            cut = cert["cuts"][0]
            if variant == "gap":
                cert["cuts"].pop(0)
            elif variant == "order":
                cut["ticks"].reverse()
            elif variant == "mass":
                cut["column"][0] = MASS+1
            elif variant == "bool":
                cut["column"][0] = False
            elif variant in ("interval", "gain"):
                cert[variant][0] = True
            elif variant == "version":
                cert["version"] = "wrong"
            elif variant == "tag":
                cut["kind"] = DIFF
            elif variant == "strict":
                cut["ticks"] = [-1024, 1024]
            elif variant == "large":
                cut["ticks"] *= 513
            else:
                cert["bad"] = "not evidence"
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                verify(*args, cert)

    def test_inputs(self):
        x = np.zeros(9)
        for bad in ((x, x, -1), (x[:7], x[:7], 0), (x, x[:8], 0), (x, x, np.nan),
                    (x, x+np.inf, 0), (x, x, True), (x[:, None], x, 0)):
            with self.assertRaises(ValueError):
                certify(*bad)
        _, e = observations(x, x, F(np.int64(3), np.int64(431)))
        self.assertIs(type(e.numerator), int)
        self.assertEqual(interval(x, x, 10**50), (-.5, .5))

    def test_whole_table(self):
        self.assertLess(audit(kernel()), F(1, S))


if __name__ == "__main__":
    unittest.main(verbosity=2)
