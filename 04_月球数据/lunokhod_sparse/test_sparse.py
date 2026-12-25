"""Synthetic controls. Only the query geometry, no scene pixels or truth files."""
import argparse
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from audit import assess
from lunokhod_sparse import (HERE, PIDS, Strip, _bounds, _permitted, coarse, core,
                            np, single_cpu)
from predict import runtime

SHARED = Path("../../..")


class TestSparse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        record = json.loads((HERE/"prediction.json").read_bytes())
        cls.lon, cls.lat = record["lon_E"], record["lat_N"]
        cls.basis = core._basis(cls.lon, cls.lat)
        cls.origins = [(900, record["first_lines"][0]), (1600, record["first_lines"][1])]
        cls.pool = runtime(SHARED.resolve()).pair(shared=SHARED.resolve())
        cls.cams = cls.pool.__enter__()
        cls.addClassCleanup(cls.pool.__exit__, None, None, None)
        cls.strips = [Strip(np.ones((400, 2300), np.float32), y, x) for x, y in cls.origins]
        xy = np.array([[e, n] for e in range(-600, 601, 100) for n in (-100, -50, 0, 50, 100)])
        xyz = np.column_stack([xy, np.full(len(xy), core.R)])@cls.basis.T
        cls.h = -1500.
        radius = core.R+cls.h+xy@np.array([.03, -.015])
        xyz *= (radius/np.linalg.norm(xyz, axis=1))[:, None]
        views = [np.array([cls.cams[pid].project(p) for p in xyz])-origin
                 for pid, origin in zip(PIDS, cls.origins)]
        cls.ties = np.column_stack([*views, np.ones(len(xyz))])
        if not all(np.all((u > 0) & (u < [2299, 399])) for u in views):
            raise AssertionError("synthetic correspondence outside strip")

    def run_injected(self, bias, bounds, strips=None):
        ties = self.ties.copy()
        ties[:, 3] += bias
        with patch.object(core, "_match", return_value=ties):
            return coarse(self.cams, self.lon, self.lat, strips or self.strips, bounds)

    def assert_refused(self, out, reason):
        self.assertEqual(out["status"], reason)
        self.assertIsNone(out["height_m"])
        self.assertIsNone(out["row_bias_px"])
        self.assertNotIn("plane_intercept_m", json.dumps(out))

    def test_camera_sign_and_crops(self):
        for bias in (-24., 0., 24.):
            out = self.run_injected(bias, [[-6000, -5000], [-2100, -700]])
            self.assertEqual(out["status"], "ok")
            self.assertEqual(out["interval_index"], 1)
            self.assertAlmostEqual(out["row_bias_px"], bias, delta=.001)
            self.assertAlmostEqual(out["height_m"], self.h, delta=.005)
            center = self.ties[len(self.ties)//2, :4]+[0, 0, 0, bias]
            np.testing.assert_allclose(np.ravel(out["strip_xy"]), center, atol=.005)

    def test_boundaries(self):
        intervals = _bounds([[-5000, -3000], [0, 2000]])
        for h in (-5000, -4999.9, -3000, 0, .1, 1999.9, 2000):
            self.assertEqual(_permitted(h, intervals)[0], "height_boundary")
        self.assertEqual(_permitted(.1001, intervals), ("ok", 1))
        self.assert_refused(self.run_injected(3, intervals), "height_outside_bounds")
        self.assert_refused(self.run_injected(3, [-1500.05, 0]), "height_boundary")
        self.assert_refused(coarse(None, 0., 0., None, []), "empty_bounds")

    def test_bad_intervals(self):
        for bounds in ([1, 1], [7, 4], [0, np.nan], [-12000, 0], [[0, 5], [4, 8]],
                       [1, 2, 3], "[-1,1]", [0, np.inf]):
            with self.assertRaises(ValueError):
                _bounds(bounds)

    def test_bad_center_and_invalid_pixels(self):
        strips = [Strip(s.data.copy(), s.top, s.left) for s in self.strips]
        x, y = self.ties[len(self.ties)//2, 2:4]
        strips[1].data[int(y)+4, int(x)] = np.nan
        self.assert_refused(self.run_injected(4., [-8000, 4000], strips), "invalid_projected_center")
        strips[0].data.fill(np.nan)
        self.assert_refused(coarse(self.cams, self.lon, self.lat, strips, [-8000, 4000]),
                            "insufficient_valid_pixels")
        self.assert_refused(coarse(self.cams, self.lon, self.lat, self.strips, [-8000, 4000]),
                            "few_spatial_matches")

    def test_double_layer(self):
        xy = np.array([[u, v] for u in (-35., 0., 35.) for v in (-35., 0., 35.)])
        h = 100.+200*(np.arange(9) % 2)
        self.assertEqual(core._fit(xy, h, np.zeros(9), 80)["status"], "mixed_support")

    def test_missing_truth(self):
        record = dict(lon_E=1., lat_N=2., prediction=dict(status="ok", height_m=100., row_bias_px=3.))
        t = dict(lon_E=1., lat_N=2., height_m=np.full((129, 129), 100.), spacing_m=1.5, row_bias_px=3.)
        self.assertEqual(assess(record, t)["passed"], 1)
        for missing in (None, {}, dict(t, row_bias_px=np.nan), dict(t, lat_N=5.),
                        dict(t, height_m=np.ones((128, 128)))):
            row = assess(record, missing)
            self.assertEqual((row["scheduled"], row["scored"], row["passed"]), (1, 0, 0))
            self.assertIsNone(row["height_error_m"])
        t["height_m"][5, 5] = np.nan
        self.assertEqual(assess(record, t)["valid_cells"], 129*129-1)
        t["height_m"][64, 64] = np.nan
        self.assertEqual(assess(record, t)["status"], "missing_truth")
        t["height_m"][64, 64] = 100.
        record["prediction"] = dict(status="height_outside_bounds")
        self.assertEqual(assess(record, t)["status"], "refused")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shared", type=Path, default=SHARED)
    args, rest = parser.parse_known_args()
    SHARED = args.shared
    with single_cpu():
        unittest.main(argv=["test_sparse.py", *rest])
