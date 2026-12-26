"""Run directly on CPU. No real sensor data required, no access to sealed cases."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model import select
from storage import save, read_case, store_case
from footprints import footprint
from dense import patch_correlation, winner, local_plane, grid


class Preflight(unittest.TestCase):
    def setUp(self):
        self.ok = dict(status="ok", refined=[dict(height_m=0., bias_px=0.), {}])

    def test_single_peak(self):
        only = dict(status="ok", refined=self.ok["refined"][:1])
        self.assertEqual(select(self.ok, only), ("no_competitor", None))
        self.assertEqual(select(self.ok, {**self.ok, "status": "ambiguous"})[0], "ambiguous")

    def test_cross_check(self):
        q = dict(status="ok", refined=[dict(height_m=40., bias_px=4.), {}])
        self.assertEqual(select(q, self.ok)[0], "ok")
        q["refined"][0]["height_m"] += 1e-5
        self.assertEqual(select(q, self.ok)[0], "conflict")
        self.assertEqual(select({**q, "status": "weak"}, self.ok)[0], "ok")

    def test_terrain(self):
        e, s = grid()
        z = -3.+.05*e-.02*s
        score, gap = np.ones_like(e), np.ones_like(s)
        x, b = local_plane(z, score, gap)
        np.testing.assert_allclose(x, z, atol=1e-9)
        np.testing.assert_allclose(b, [-3., .05, -.02], atol=1e-9)
        with self.assertRaisesRegex(ValueError, "plane_support"):
            local_plane(z, score, gap*0)

    def test_volume(self):
        h = np.arange(-20., 20.1, 2.)
        z = np.array([[.2, 1.2], [-5.51, 20.]])
        c = 1.-.01*(h[:, None, None]-z)**2
        hhat, _, _ = winner(c, h)
        self.assertTrue(np.isnan(hhat[1, 1]))
        np.testing.assert_allclose(hhat[z < 19.], z[z < 19.], atol=1e-10)
        a = np.arange(400, dtype=float).reshape(1, 20, 20)
        cc = patch_correlation(a, 2*a+.5, 9)
        self.assertTrue(np.isnan(cc[:, :4]).all())
        self.assertAlmostEqual(cc[0, 9, 9], 1., places=12)
        a[0, 8, 8] = np.nan
        self.assertTrue(np.isnan(patch_correlation(a, a, 9)[0, 9, 9]))

    def test_footprint(self):
        e, s = grid()
        z = 5.+.05*e+.012*s
        m = np.ones_like(e, bool)
        p = footprint(z, m, 136.8, 52.9)
        self.assertAlmostEqual(p["d40_m"], 5., places=10)
        self.assertAlmostEqual(p["shifted40_m"][0], 7.5, places=10)
        m[48, 82] = False
        q = footprint(z, m, 136.8, 52.9)
        self.assertTrue(q["nominal40"])
        self.assertFalse(q["guard40"])
        m[48, 48] = False
        self.assertIsNone(footprint(z, m, 136.8, 52.9)["d40_m"])

    def test_write_once(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            payload = dict(u=np.zeros((10, 10)))
            store_case(p, "k", "a", {"status": "ok"}, payload)
            store_case(p, "k", "a", {"status": "ok"}, payload)
            with self.assertRaises(ValueError):
                read_case(p, "k", "b")
            with self.assertRaises(ValueError):
                save(p/"k/receipt.json", b"changed")
            np.savez(p/"k/maps.npz", u=np.ones((10, 10)))
            with self.assertRaises(ValueError):
                read_case(p, "k", "a")


if __name__ == "__main__":
    unittest.main(verbosity=2)
