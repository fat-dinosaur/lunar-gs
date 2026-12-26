"""Small deterministic tests. No access to private records."""
import unittest
from fractions import Fraction as F
import numpy as np
import audit68 as review
import geometry68 as g
from paired_relief.sensor import N, X, PIECES, observe


class Checks(unittest.TestCase):
    def setUp(self):
        self.z = 4*(g.X-16)-8*(g.Y-16)
        self.f = 32*np.maximum(0, 12-np.maximum(abs(g.X-16), abs(g.Y-16)))

    def test_soft_both_directions(self):
        for s in (-1, 1):
            boxed, _ = g.hulls(s*self.f, s*self.f, [])
            v = g.movement(self.z, boxed)
            np.testing.assert_array_equal(v, s*self.f)
            self.assertEqual(g.worst(v, boxed)[0], 1)
            self.assertIn((s, 16, 16), [b.key for b in boxed])
        excluded = self.f.copy()
        excluded[0] = 1
        self.assertFalse(g.member(excluded, 16, 16, excluded, excluded))
        invalid = self.f.copy()
        invalid[16*33+23] += 64
        self.assertFalse(g.member(invalid, 16, 16, invalid, invalid))

    def test_disjoint_unary_intervals(self):
        _, local = g.support(16, 16)
        a, c = self.f.copy(), self.f.copy()
        p = 16*33+17
        c[p] += 12
        self.assertIsNone(g.skip_gaps(a.copy(), c.copy(), [(p, a[p]-1, c[p]+1)], local))
        l, u = g.skip_gaps(a.copy(), c.copy(), [(p, a[p]-1, c[p])], local)
        self.assertEqual(l[p], c[p])
        self.assertEqual(u[p], c[p])
        l, u = g.skip_gaps(a.copy(), c.copy(), [(p, a[p], c[p]+1)], local)
        self.assertEqual(l[p], a[p])
        self.assertEqual(u[p], a[p])

    def test_single_shared_shift_and_sign(self):
        for s in (-1, 1):
            broad = g.make(s, 16, 16, 0*self.f, self.f)
            lo = s*self.f+21
            found = g.coupled([broad], lo, lo)
            self.assertEqual(len(found), 1)
            np.testing.assert_array_equal(found[0].a, self.f)
            np.testing.assert_array_equal(found[0].c, self.f)
            self.assertFalse(g.coupled([broad], lo, lo, (-20, 20)))
            lo[0] -= 1
            self.assertFalse(g.coupled([broad], lo, lo))

    def test_edge_protection_locks_a_point(self):
        # An unrestricted point step need not obey a protected height difference.
        z = self.z
        a = np.zeros(g.P, dtype=int)
        c = np.zeros_like(a)
        a[16*33+16], c[16*33+16], c[16*33+20] = 8, 12, 12
        b = g.make(1, 16, 16, a, c)
        self.assertEqual(g.movement(z, [b]).max(), 0)
        self.assertEqual(g.movement(z, [b], protect=False).max(), 8)

    def test_same_codes_control(self):
        # Constant radiance gives a real same-code pair under the exact integer sensor.
        h = np.maximum(0, 13-np.maximum(abs(X[None, :]-16), abs(np.arange(N)[:, None]-16)))*14
        h = h.astype(np.int64)
        plane = np.broadcast_to(X-16, h.shape).copy()
        noise = np.zeros((2, N, N), dtype=np.int64)
        rad = np.full((N, PIECES), 2048, dtype=np.int64)
        codes1 = observe(plane+h, rad, [-3, 7], noise)[0]
        codes2 = observe(plane-h, rad, [-3, 7], noise)[0]
        np.testing.assert_array_equal(codes1, codes2)
        z = plane[:, 8:41].ravel()*4
        worlds, _ = review.infer(codes1, z)
        for live in worlds.values():
            self.assertEqual(len(live), 50)
            self.assertFalse(g.movement(z, live).any())

    def test_contact_and_integral(self):
        from contacts68 import conflict
        from inverse68 import matrix
        flat = np.full((2, 1, 33), 2048, dtype=np.int64)
        self.assertIsNone(conflict((flat, flat), 0, 16, 0))
        impossible = flat.copy()
        impossible[0] = 0
        impossible[1] = 4096
        self.assertGreater(conflict((impossible, impossible), 0, 16, 0)[0], 0)
        for p in (-16, 16):
            m = matrix((X-16)*p, [-8, 8])
            np.testing.assert_array_equal(m.sum(axis=1), np.full(66, 16384))

    def test_delta_validation(self):
        from inverse68 import delta
        from witness68 import patch
        a = np.zeros((3, 4), dtype=np.int64)
        b = np.arange(12).reshape(3, 4)
        b[1, :] = -4
        np.testing.assert_array_equal(patch(a, delta(a, b)), b)
        for bad in ([[12, 1, 0]], [[-1, 2, 1]], [[1, 2, 1], [2, 1, 0]]):
            with self.assertRaises(ValueError):
                patch(a, bad)

    def test_effective_coordinates(self):
        # Original affine row, including extreme offsets and slopes.
        for step in (-F(1, 4), F(1, 4)):
            for d0 in (-F(1, 16), F(1, 16)):
                for d1 in (-F(1, 16), F(1, 16)):
                    mu, delta = (d0+d1)/2, d1-d0
                    x = 3-mu
                    h = step*x-1
                    self.assertEqual(x-h/2+d0, 3-(h+delta)/2)
                    self.assertEqual(x+h/2+d1, 3+(h+delta)/2)
                    self.assertLessEqual(abs(step*3-1-h), F(1, 64))


if __name__ == "__main__":
    unittest.main()
