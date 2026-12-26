"""Tests allowed before the real image release. No file access to real rasters."""
import json
import unittest
from pathlib import Path
import numpy as np
from model import METHODS, UPDATES
from prediction_stage import inputs, inventory
from predict_track import audit_arrays, reduce_maps, binding
from sensor import WIDTH, SCIENCE, MIN_DN, SCALE, positions, to_if, strips_at


def flat():
    z = np.zeros((97, 97))
    a = {m: z.copy() for m in METHODS}
    a["slopes"] = np.zeros((2, *z.shape, 2))
    yes = np.ones_like(z, bool)
    for m in ("stereo", *UPDATES):
        a[m+"_inside"] = yes.copy()
    for m in UPDATES:
        for suffix in ("_valid", "_usable"):
            a[m+suffix] = yes.copy()
    a.update(fixed=yes.copy(), common=yes.copy())
    return a


class FakeCam:
    nl = 52224
    span = SCIENCE

    def project(self, point):
        return (2500., 302.6)

    def inside(self, sample, line):
        return 0 <= line < self.nl


class TestSensor(unittest.TestCase):
    def test_geometry_keys(self):
        a = positions()
        self.assertEqual(len(a), 154)
        self.assertEqual(list(a[0]), ["date", "row", "utc", "lon_E", "lat_N"])
        self.assertEqual((a[-1]["date"], a[-1]["row"]), ("20080326", "16970"))
        self.assertNotEqual(binding(a[0], "x", 1), binding(a[0], "y", 1))

    def test_allowlist(self):
        paths = inventory()+list(inputs())
        self.assertEqual(len(set(paths)), len(paths))
        self.assertEqual(len(inputs()), 19)
        self.assertFalse(any(s in p for p in paths for s in ("lalt_raw", "lalt_flags", ".TAB", "truth")))
        self.assertTrue(all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in paths))

    def test_dn(self):
        x = np.full((2, WIDTH), 7, dtype="<i2")
        x[1, 88:94] = [-32768, -32753, MIN_DN, -1, 0, 32767]
        y = to_if(x)
        self.assertEqual(y.dtype, np.float32)
        self.assertTrue(np.isnan(y[:, :40]).all() and np.isnan(y[:, 5040:]).all())
        self.assertTrue(np.isfinite(y[0, 40:5040]).all())
        self.assertTrue(np.isnan(y[1, 88:90]).all())
        np.testing.assert_array_equal(y[1, 90:94], (x[1, 90:94]*SCALE).astype("f4"))
        with self.assertRaises(ValueError):
            to_if(x.astype(">i2"))

    def test_raw_order(self):
        from model import orbit
        a = np.broadcast_to(np.arange(600, dtype="<i2")[:, None], (600, WIDTH))
        cams = {k: FakeCam() for k in orbit.PIDS}
        strips = strips_at(cams, 136., 52., [a, a])
        self.assertEqual([s.top for s in strips], [103, 103])
        self.assertAlmostEqual(strips[0].data[0, 40], 103*SCALE)
        self.assertAlmostEqual(strips[1].data[-1, 5039], 502*SCALE)

    def test_apertures(self):
        a = flat()
        a["gs"] += .03
        result = reduce_maps(a, 136.8, 52.9)
        self.assertAlmostEqual(result["common"]["gs"]["d40_m"], .03, places=9)
        a["joint_usable"][48, 48] = a["common"][48, 48] = False
        result = reduce_maps(a, 136.8, 52.9)
        self.assertTrue(result["fixed"]["plane"]["nominal40"])
        for m in METHODS:
            self.assertIsNone(result["common"][m]["d40_m"])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_partial_failure(self):
        for name in ("gs_inside", "inverse_usable", "joint_valid", "common", "fixed"):
            a = flat()
            a[name][48, 48] = False
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit_arrays(a)
        self.assertEqual(reduce_maps({}, 136., 52.), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
