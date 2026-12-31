"""Hand-built tests only. No panel or key access."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import product
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码"/"ellipsoid_gs"))
import explain83 as alg
from explain83_bounds import S, exp_minus
from recheck import verify


def ray_fixture(eps, target=None):
    def g(z, left, right):
        d, e = -2*math.log(left), -2*math.log(right)
        r = (1-.01*d)/(d-e)
        s = math.sqrt(r*(1-.01*e))
        return dict(xyz=[1., math.sqrt(r*e), z], scale=[s, s, .1*z], quat=[1., 0., 0., 0.])
    k = g(2., .75, 1.)
    k.update(gray=.3, alpha=2/3)
    return dict(cam=[1., 1., 0.], pixels=[[0, 0, 0], [1, 0, 0]], bg=0.,
                old=[k], options=[g(1., 1/6, 1/4)], interval=[0., 1.],
                image=target or [1/3, 11/24], eps=eps, id="test")


class Checks(unittest.TestCase):
    def test_aj(self):
        y = Q(9, 40), Q(3, 5), Q(3, 5)
        A = Q(2, 5), Q(4, 5), Q(2, 5)
        g = Q(1, 16), Q(1, 2), Q(1)
        def forward(a, u, c):
            return tuple(x*(1-a*h)*u+a*h*c for x, h in zip(A, g))
        def dual(image):
            i, j, k = image
            b = Q(16, 15)*(k-i)
            u = Q(5, 2)*(i-b/16)
            w = Q(5, 2)*(b-2*(j-Q(4, 5)*u))
            return b-Q(3, 5)*w+Q(2, 5)*u, Q(2, 5)*u-w
        self.assertEqual(y, tuple((x+Q(4, 5)*h)/2 for x, h in zip(A, g)))
        for k, cut in enumerate((Q(2, 5), Q(0))):
            model = max(dual(forward(a, u, c))[k] for a, u, c in product(
                [Q(2*k, 5), Q(2*(k+1), 5)], (0, 1), (0, 1)))
            self.assertEqual(model, cut)
            obs = min(dual([x+j*Q(1, 200) for x, j in zip(y, signs)])[k]
                      for signs in product((-1, 1), repeat=3))
            self.assertGreater(obs, cut)

    def test_two_readouts(self):
        # Exact identity, algebraic boundary, then projected binary64 neighbourhoods.
        for a, u, c in product((Q(0), Q(1, 7), Q(1)), repeat=3):
            d = (1-a/6)*u/2+a*c/6-Q(1, 3)
            e = (1-a/4)*u*Q(2, 3)+a*c/4-Q(11, 24)
            self.assertEqual((2+a)*a*(c-1), 1+a/2-a*a+(-96+24*a)*d+(72-12*a)*e)
        u = Q(9, 22)
        self.assertEqual((Q(5, 12)*u+Q(1, 6)-Q(1, 3), u/2+Q(1, 4)-Q(11, 24)),
                         (Q(1, 264), -Q(1, 264)))
        for eps, want in [(1/265, "excluded"), (1/263, "feasible")]:
            case = ray_fixture(eps)
            scene = alg.Scene(case)
            box = [[0., 1.]]*2
            p = alg.Problem(scene, 0, box)
            r = alg.solve(p)
            self.assertEqual(r["status"], want)
            verify(case, 0, box, False, r)
            if want == "excluded":
                self.assertGreater(len(r["cover"]), 1)
                self.assertEqual(alg.solve(p, max_nodes=1)["status"], "unknown")
                with self.assertRaises(ValueError):
                    p.verify(dict(r, cover=r["cover"][:-1]))

    def test_endpoint_trap(self):
        case = ray_fixture(.0001, [1/12, 1/8])
        case["old"][0]["gray"] = 0.
        p = alg.Problem(alg.Scene(case), 0, [[0., 0.], [1., 1.]])
        self.assertFalse(p.witness(0., [0., 1.]))
        self.assertFalse(p.witness(1., [0., 1.]))
        self.assertTrue(p.witness(.5, [0., 1.]))
        self.assertEqual(alg.solve(p)["status"], "feasible")

    def test_mutation(self):
        case = ray_fixture(.0001)
        scene = alg.Scene(case)
        for mode in alg.MODES:
            record = alg.classify(scene, mode)
            alg.validate_report(scene, record, verify)
            with self.assertRaises(ValueError):
                alg.validate_report(scene, dict(record, members=record["members"][:-1]))
        p = alg.Problem(scene, -1, [[0., 1.]])
        with self.assertRaises(ValueError):
            p.verify(dict(status="excluded", cover=[[0, 0, [0, 0]]]))
        with self.assertRaises(ValueError):
            p.verify(dict(status="feasible", a=0., x=[.4]))

    def test_no_stale_or_restricted_write(self):
        case = ray_fixture(.0001, [.15, .2])
        scene = alg.Scene(case)
        r = alg.classify(scene)
        self.assertEqual(r["label"], "keep")
        alg.field(scene, r)
        with self.assertRaises(ValueError):
            alg.field(scene, alg.classify(scene, "fixed"))
        case["bg"] = .9
        with self.assertRaises(ValueError):
            alg.field(scene, r)
        with self.assertRaises(ValueError):
            alg.validate_report(scene, r)

    def test_posthoc_eye_contrast(self):
        # Designed after opening the panel. Not part of the blind predictions.
        case = ray_fixture(1e-6, [.4, .25])
        case["interval"] = [.25, .75]
        old = case["old"][0]
        old.update(xyz=[.5, 0., 2.], alpha=.8, gray=.4,
                   scale=[math.sqrt(.25/(-2*math.log(.625))-.0025), .5, .2])
        target = dict(xyz=[0., 0., 1.], scale=[math.sqrt(1/(2*math.log(4))-.01), .2, .1],
                      quat=[1., 0., 0., 0.])
        case["options"] = [target, dict(target, xyz=[.5, 0., 1.])]
        scene = alg.Scene(case)
        main, independent = (alg.classify(scene, m) for m in ("joint", "separate"))
        for report in (main, independent):
            alg.validate_report(scene, report, verify)
        self.assertEqual((main["label"], main["index"]), ("insert", 0))
        self.assertEqual(independent["label"], "keep")
        verify(case, 0, [[0., 1.]]*2, False, dict(status="feasible", a=.5, x=[.4, .6]))

    def test_exp(self):
        with localcontext() as ctx:
            ctx.prec = 100
            for x in [Q(n, 128) for n in range(500)]+[Q(27), Q(95), Q(96), Q(1, 10**36)]:
                lo, hi = exp_minus(x)
                true = (-Decimal(x.numerator)/x.denominator).exp()*S
                self.assertLessEqual(lo, true)
                self.assertGreaterEqual(hi, true)

    def test_wide_addresses(self):
        # Arbitrary sparse coordinates, >2^31 pixel index under a flattened canvas.
        case = ray_fixture(.0001)
        case["pixels"] = [[0, 65536, 65536], [1, 65535, 65535]]
        case["image"] = [0., 0.]
        scene = alg.Scene(case)
        report = alg.classify(scene)
        alg.validate_report(scene, report, verify)
        self.assertEqual(report["label"], "keep")


if __name__ == "__main__":
    unittest.main(verbosity=2)
