"""Offline checks, independent quadrature, endpoint handling and aliasing cases."""
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import ndtr

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psf_displacement import certify, interval, project, safe_step, verify, _walk
from psf_displacement.audit import audit
from psf_displacement.benchmark import signal
from psf_displacement.proof import (BEND, Column, D, H, LIMIT, MASS, S, TAIL,
                                    VERSION, inputs, kernel, result)


class Proof(unittest.TestCase):
    def test_r050_integer_ratio(self):
        from psf_displacement.proof import number
        subtle=Fraction(np.int64(17),np.int64(283))
        x=number(subtle)
        self.assertEqual(x,Fraction(17,283))
        self.assertTrue(all(type(k) is int for k in x.as_integer_ratio()))
        y=[.375,.5,.625]
        self.assertEqual(interval(y,y,subtle),(-.5,.5))
        bad=dict(version=VERSION,status="bounded",interval=[1/2048,.5],
                 cuts=[dict(column=[-129,0],ticks=[-1024,1])])
        with self.assertRaisesRegex(ValueError,"unproved cut"):
            verify([Fraction(np.int64(1))],[1.],0,bad)

    def test_independent_kernel(self):
        table = kernel()
        self.assertLess(audit(table), Fraction(1, S))
        self.assertFalse(table.flags.writeable)
        u = np.arange(len(table))/D-8.5
        actual = ndtr((.5-np.abs(u))/.75)-ndtr((-.5-np.abs(u))/.75)
        self.assertLess(np.max(np.abs(actual-table/S)), 1/S)

    def test_integer_nodes_direct_and_overflow(self):
        rng = np.random.default_rng(180503)
        c = rng.integers(-100000, 100000, size=34).tolist()
        v, eps = inputs([.5]*17, [.4]*17, .001)
        table = list(map(int, kernel()))
        half = len(table)//2
        plane = Column(v, eps, c)
        for d in (-LIMIT, -109, 0, LIMIT):
            # Scalar summation uses the continuous-domain coordinates directly.
            total = 0
            for u in range(-17*D, 17*D+1, D//H):
                value = 0
                for k, weight in enumerate(c):
                    r = u-(k % 17-8)*D-(d if k >= 17 else 0)
                    if abs(r) <= half:
                        value += table[half+r]*weight
                total += max(value, 0)
            self.assertEqual(plane.support(d), total)
        for k in (0, 16, 17, 33):
            column = [0]*34
            column[k] = MASS
            p = Column(v, eps, column)
            for d in (-LIMIT, 0, LIMIT):
                self.assertLessEqual(abs(p.support(d)-MASS*S*H), 8705*MASS)
                self.assertGreater(p.support(d), 0)

    def test_support_continuous_and_noise(self):
        # For c=(-1,1), exact support is mass of K between -|d|/2 and |d|/2.
        # Unimodality gives a single crossing at d/2.
        v, e = inputs([.4], [.6], .01)
        p = Column(v, e, [-1, 1])
        self.assertTrue(p.proves(-D//4, D//4))
        self.assertFalse(p.proves(-LIMIT, LIMIT))
        for a, b in ((-710, 141), (12, 154), (-1024, -23), (10, 11)):
            upper = (Fraction(max(p.support(a), p.support(b)), S*H)
                     +2*(Fraction(18, S)+TAIL+BEND/(H*H))
                     +BEND*Fraction((a-b)**2, 2*D**2))
            t = np.linspace(a/D, b/D, 531)
            mass = (signal("step", np.abs(t)/2+.27)-signal("step", -np.abs(t)/2+.27))/.72
            self.assertLessEqual(float(mass.max()), float(upper))
        # Noise belongs to each sample, not to the pair only.
        v, e = inputs([.375], [.625], .125)
        self.assertFalse(Column(v, e, [-1, 1]).proves(0, 0))

    def test_evidence_and_tamper(self):
        data = json.loads(Path(__file__).with_name("example.json").read_text(encoding="utf8"))
        args = data["y"], data["z"], data["eps"]
        cert = data["certificate"]
        lo, hi = verify(*args, cert)
        self.assertTrue(0 < lo <= data["injected"] <= hi)
        self.assertLess(hi-lo, .05)
        for change in ("hull", "ticks", "direction", "mass", "empty", "input", "version"):
            bad = deepcopy(cert)
            inp = args
            cut = bad["cuts"][0]
            if change == "hull":
                bad["interval"] = [0., 0.]
            elif change == "ticks":
                cut["ticks"] = [-1024, 1024]
            elif change == "direction":
                cut["column"] = [-x for x in cut["column"]]
            elif change == "mass":
                cut["column"][0] = MASS+1
            elif change == "empty":
                bad["cuts"] = []
            elif change == "input":
                inp = data["y"], data["z"], .5
            else:
                bad["version"] = "wrong"
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(*inp, bad)

    def test_budget_and_no_invented_intersection(self):
        v, e = inputs([1.], [0.], 0.)
        p = Column(v, e, [1, -1])
        for budget in (0, 1):
            self.assertEqual(_walk(p, -LIMIT, LIMIT, budget), [-LIMIT])
        self.assertEqual(result([(-100, 200)]), ("unknown", [-.5, .5]))
        self.assertEqual(result([(400, LIMIT), (-LIMIT, -400), (-300, 300)]),
                         ("bounded", [-400/D, 400/D]))
        self.assertEqual(result([(-LIMIT, 0), (0, LIMIT)]), ("conflict", [-.5, .5]))
        c = certify([1.], [0.], 0.)
        self.assertEqual(c["status"], "conflict")
        self.assertEqual(verify([1.], [0.], 0., c), (-.5, .5))

    def test_alias_and_uninformative(self):
        self.assertEqual(interval([.25]*9, [.25]*9, 0.), (-.5, .5))
        self.assertEqual(interval([-.01], [.01], .01), (-.5, .5))
        # Two nonconstant radiances have different frequencies, but identical
        # sampled observations with opposite displacements.
        def pair(freq, displacement):
            w = 2*math.pi*freq
            transfer = math.exp(-.5*(.75*w)**2)*math.sin(w/2)/(w/2)
            self.assertLess(.001/transfer, .5)
            t = np.arange(-4, 5)
            return np.array([.5+.001*np.cos(w*(t+d)+.17) for d in (0., displacement)])
        a, b = pair(1/3, .4), pair(-2/3, -.2)
        np.testing.assert_allclose(a, b, rtol=0, atol=2.e-12)
        lo, hi = interval(*a, 2.e-12)
        self.assertTrue(lo <= -.2 and hi >= .4)

    def test_sign_and_endpoints(self):
        t = np.arange(-4, 5)
        y = signal("boxes", t)
        for d in (-.5, -.23, 0., .23, .5):
            z = signal("boxes", t+d)
            cert = certify(y, z, 2.e-12)
            lo, hi = verify(y, z, 2.e-12, cert)
            self.assertTrue(lo <= d <= hi and hi-lo < .08)
            if d:
                self.assertTrue(lo > 0 if d > 0 else hi < 0)
        self.assertLess(interval(z, y, 2.e-12)[1], 0.)

    def test_scalar_steps(self):
        xs = np.linspace(-.5, .5, 9).tolist()
        for a in xs:
            for b in xs:
                if a > b:
                    continue
                for d in (a, (a+b)/2, b):
                    for p in xs:
                        self.assertLessEqual(abs(project(p, (a, b))-d), abs(p-d))
                        for init in xs:
                            z = safe_step(init, p, (a, b))
                            self.assertTrue(min(p, init) <= z <= max(p, init))
                            self.assertLessEqual(abs(z-d), abs(init-d))

    def test_invalid(self):
        for args in (([], [], 0), ([.1]*4, [.1]*4, .01), ([.5], [True], .01),
                     ([.1]*19, [.1]*19, 0), ([0.], [.01], -.1),
                     ([np.inf], [0.], 0.), ([0.], [0.], np.nan)):
            with self.assertRaises(ValueError):
                interval(*args)
        with self.assertRaises(ValueError):
            verify([.3], [.3], 0, dict(version=VERSION, cuts=[dict(column=[1, 0], ticks=[0, 0])]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
