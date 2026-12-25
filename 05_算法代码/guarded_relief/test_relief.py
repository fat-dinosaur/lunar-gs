"""Purely constructed examples. No corpus, seed files or formal world generation."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from . import OUTPUTS, contrasts, predict, symmetric, verify_action, verify_optimum
from .solver import JOINT, _closest, _closure, _optimize


def _zero():
    return np.zeros((33, 33), dtype=np.float64)


def _edge():
    # Unit height, vertical black-to-white material edge at x=16.
    # Its projections are exactly the two box boundaries 15.5 and 16.5.
    codes = np.zeros((2, 33, 33), dtype=np.int32)
    for k in (0, 1):
        codes[k, :, 15+k] = 512
        codes[k, :, 16+k] = 3584
        codes[k, :, 17+k:] = 4096
    return codes


class TestOptimization(unittest.TestCase):
    def test_small_enumeration_and_false_certificate(self):
        rng = np.random.default_rng(16)
        points = np.array(list(product(range(-3, 4), repeat=3)), dtype=np.int64)
        anchored = np.column_stack((np.zeros(len(points), dtype=np.int64), points))
        differences = anchored[:, None, :] - anchored[:, :, None]
        for _ in range(100):
            w = rng.integers(0, 4, size=(4, 4), dtype=np.int64)
            np.fill_diagonal(w, 0)
            target = rng.integers(-5, 6, size=3, dtype=np.int64)
            possible = points[np.all(differences <= w, axis=(1, 2))]
            best = min(possible, key=lambda x: (np.abs(x-target).sum(), *np.abs(x)))
            self.assertTrue(np.array_equal(_closest(_closure(w), target), best))

        # v1-v0 <= 0 conflicts with target (0,1). An identity permutation
        # pretends the dual bound is zero. It must not silently pass.
        w = np.array([[0, 1, 1], [0, 0, 0], [0, 1, 0]], dtype=np.int64)
        bad = (np.arange(2), np.arange(2))
        with patch("guarded_relief.solver.linear_sum_assignment", return_value=bad):
            with self.assertRaises(ArithmeticError):
                _closest(_closure(w), np.array([0, 1]))

    def test_tie_counterexample(self):
        z, lo, hi = _zero(), _zero(), _zero()
        lo[0, :2], hi[0, :2] = (-5/32, 3/32), (-3/32, 5/32)
        out = _optimize(z, lo, hi, z)
        x = out["direct"]
        np.testing.assert_array_equal(x[0, :2], (-2/32, 6/32))
        self.assertTrue(verify_optimum(x, z, lo, hi, name="direct"))
        other = x.copy()
        other[0, :2] = (-6/32, 2/32)
        self.assertTrue(verify_action(other, z, lo, hi))
        with self.assertRaisesRegex(ValueError, "lexicographically"):
            verify_optimum(other, z, lo, hi, name="direct")
        with self.assertRaisesRegex(ValueError, "improving"):
            verify_optimum(z, z, lo, hi, name="direct")

    def test_random_profiles_independent_checks(self):
        rng = np.random.default_rng(53492)
        for _ in range(3):
            def surface():
                increments = rng.integers(-16, 17, (33, 33))
                return np.clip(np.cumsum(increments, axis=1)/64, -4, 4)
            z, t = surface(), surface()
            lo = np.maximum(-4, t-rng.integers(0, 64, (33, 33))/256)
            hi = np.minimum(4, t+rng.integers(0, 64, (33, 33))/256)
            gs = rng.standard_normal((33, 33))
            out = _optimize(z, lo, hi, gs)
            alt = _optimize(z, lo, hi, -gs)
            for name, x in out.items():
                self.assertTrue(verify_optimum(x, z, lo, hi, name=name, gs=gs))
                self.assertTrue((np.abs(x-t) <= np.abs(z-t)).all())
                self.assertTrue((np.abs(contrasts(x)-contrasts(t)) <=
                                 np.abs(contrasts(z)-contrasts(t))).all())
                if not name.startswith("proposed"):
                    np.testing.assert_array_equal(x, alt[name])
            a, b = out["direct1"], out["proposed1"]
            np.testing.assert_array_equal(np.abs(b-t)-np.abs(a-t), np.abs(a-b))
            self.assertGreaterEqual(np.abs(out["direct"]-z).sum(), np.abs(a-z).sum())

    def test_dictionary_and_unprotected_cancellation(self):
        z, t, x = _zero(), _zero(), _zero()
        t[7, 12], t[7, 20] = 1/8, -1/8
        x[7, 12] = 1/8
        self.assertTrue(verify_action(x, z, t, t, q=1))
        self.assertEqual(contrasts(t).shape, (33, 3, 2))
        np.testing.assert_array_equal(contrasts(t)[7, 0], (1/8, -1/8))
        self.assertEqual(symmetric(t).shape, (33, 3))
        self.assertEqual(symmetric(t)[7, 0], 0)
        self.assertEqual(symmetric(x)[7, 0], 1/16)
        linear = np.tile((np.arange(33)-16)/16, (33, 1))
        np.testing.assert_array_equal(contrasts(linear)[0],
                                      ((-1/4, 1/4), (-1/2, 1/2), (-3/4, 3/4)))
        t[7, 16] = 1/8
        with self.assertRaisesRegex(ValueError, "contrast"):
            verify_action(x, z, t, t)

    def test_limits_and_round_trip(self):
        z, t = _zero(), _zero()
        t[4, 4] = 1/16
        x = 2*t
        self.assertTrue(verify_action(x, z, t, t))
        with self.assertRaisesRegex(ValueError, "point"):
            verify_action(x, z, t, t, q=1)
        for change in (2**-40, 2**-49):
            y = x.copy()
            y[4, 4] += change
            with self.assertRaises(ValueError):
                verify_action(y, z, t, t)
        with self.assertRaisesRegex(ValueError, "slope"):
            verify_action(5*t, z, 5*t, 5*t)
        with self.assertRaisesRegex(ValueError, "inverted"):
            verify_action(z, z, t, z)


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.threads)

    def test_edge_vs_e011_and_lock(self):
        from guarded_gs import predict as e011

        c, z = _edge(), _zero()
        out = predict(c, z, verified_nonempty=True)
        self.assertEqual(tuple(out), OUTPUTS)
        np.testing.assert_array_equal(c, _edge())
        np.testing.assert_array_equal(z, _zero())
        for a in out.values():
            self.assertEqual(a.shape, (33, 33))
            self.assertEqual(a.dtype, np.float64)
        old = e011(c, z, verified_nonempty=True)
        for name in ("gs", "lower", "upper", "guard"):
            np.testing.assert_array_equal(out[name], old["proposal" if name == "gs" else name])
        lo, hi = out["lower"], out["upper"]
        self.assertTrue(((lo <= 1) & (1 <= hi)).all())
        with self.assertRaisesRegex(ValueError, "contrast"):
            verify_action(out["boundary"], z, lo, hi)
        self.assertEqual(np.count_nonzero(out["direct"]), 33 * 6)
        for name in JOINT:
            x = np.frombuffer(out[name].astype("<f8").tobytes(), "<f8").reshape(33, 33)
            self.assertTrue(verify_optimum(x, z, lo, hi, name=name, gs=out["gs"]))
            self.assertTrue((x[:, 16] == 0).all())

    def test_no_authorization_or_contradiction(self):
        z = _zero()
        impossible = np.zeros((2, 33, 33), dtype=np.int32)
        impossible[:, :, 16] = 4096
        for out in (predict(_edge(), z), predict(impossible, z, verified_nonempty=True)):
            for name in ("guard", "boundary", *JOINT):
                np.testing.assert_array_equal(out[name], z)
        self.assertTrue(np.isnan(out["lower"]).all() and np.isnan(out["upper"]).all())

    def test_uniform_tilt_and_validation(self):
        c = np.full((2, 33, 33), 2048, dtype=np.int32)
        z = np.tile((np.arange(33)-16)/4, (33, 1))
        out = predict(c, z, verified_nonempty=True)
        for name in ("guard", "boundary", *JOINT):
            np.testing.assert_array_equal(out[name], z)
        with self.assertRaises(TypeError):
            predict(c, z, verified_nonempty=1)
        with self.assertRaises(TypeError):
            predict(c, z.astype(np.float32))
        with self.assertRaises(TypeError):
            predict(c.astype(np.uint32), z)
        with self.assertRaises(ValueError):
            predict(c, z + 1/64)
        z[0, 1] += 1/64
        with self.assertRaises(ValueError):
            predict(c, z)
