"""Synthetic controls using the actual E007 cameras, no imagery or truth read."""
import argparse
import json
from pathlib import Path
import unittest

from compare import compare
from predict import runtime
from wide_coarse import (HERE, PIDS, R, _basis, _dedup, _estimate, _fit, _solve,
                         coarse, np, single_cpu)

SHARED = Path("../../..")


def make_xyz(xy, h, basis):
    vectors = np.column_stack([xy, np.full(len(xy), R)])@basis.T
    return vectors*((R+h)/np.linalg.norm(vectors, axis=1))[:, None]


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read only the query coordinates and first lines from the frozen record.
        r = json.loads((HERE/"predictions.json").read_bytes())["predictions"][1]
        cls.lon, cls.lat, cls.first = r["lon_E"], r["lat_N"], np.array(r["first"])
        cls.basis = _basis(cls.lon, cls.lat)
        cls.pool = runtime(SHARED.resolve()).pair(shared=SHARED.resolve())
        cls.cams = cls.pool.__enter__()
        cls.addClassCleanup(cls.pool.__exit__, None, None, None)

    def test_exact_anchor(self):
        cams = [self.cams[k] for k in PIDS]
        xy = np.array([[e, n] for e in range(-600, 601, 100) for n in (-100, -50, 0, 50, 100)])
        h = -2150.+xy@np.array([.015, -.02])
        xyz = make_xyz(xy, h, self.basis)
        uv = np.concatenate([np.array([c.project(p) for p in xyz]) for c in cams], axis=1)
        for delta in (-24., 0., 24.):
            obs = uv+[0, -float(self.first[0]), 0, delta-self.first[1]]
            ties = np.column_stack([obs, np.ones(len(obs))])
            diag = {}
            status, result = _solve(cams, ties, self.first, diag)
            self.assertEqual(status, "ok")
            self.assertAlmostEqual(diag["line_delta_px"], delta, delta=.001)
            self.assertLess(np.linalg.norm(result[0]-xyz, axis=1).max(), .005)
            status, fit = _estimate(*result, self.basis, diag)
            self.assertEqual(status, "ok")
            self.assertAlmostEqual(fit["plane_intercept_m"], -2150, delta=.005)

    def test_all_invalid(self):
        images = np.full((2, 400, 5064), np.nan, np.float32)
        images[:, :, :40] = 1.
        out = coarse(self.cams, self.lon, self.lat, images, self.first)
        self.assertEqual((out["status"], out["candidates"]), ("no_features", []))
        with self.assertRaises(ValueError):
            coarse(self.cams, self.lon, self.lat, images[:, :, :5000], self.first)
        with self.assertRaises(ValueError):
            coarse(self.cams, self.lon, self.lat, images, [-1, 1234])

    def test_double_layer_and_row(self):
        xy = np.array([[x, y] for x in (-35., 0., 35.) for y in (-35., 0., 35.)])
        h = 975.+200*(np.arange(9) % 2)
        xyz = make_xyz(xy, h, self.basis)
        diag = {}
        status, best = _estimate(xyz, np.zeros(9), self.basis, diag)
        self.assertIsNone(best)
        self.assertEqual(status, "mixed_support")
        self.assertGreater(diag["fits"][0]["residual_gap_m"], 190.)
        self.assertEqual(_fit(xy, h*0, np.ones(9), 80)["status"], "local_line_mismatch")

    def test_extrapolation(self):
        xy = np.array([[i, j] for i in (-20, 20, 40, 60) for j in (-20, 20, 40, 60)
                       if i+j > 0])
        self.assertEqual(_fit(xy, np.zeros(len(xy)), np.zeros(len(xy)), 140)["status"],
                         "outside_hull")
        self.assertEqual(_estimate(make_xyz(xy[:7], np.zeros(7), self.basis),
                                   np.zeros(7), self.basis, {})[0], "no_local_support")

    def test_duplicate_views(self):
        t = np.array([[1., 1., 40., 5., .6], [2., 2., 80., 5., .9],
                      [100., 1., 79., 5., .5], [250., 4., 260., 5., .3]])
        np.testing.assert_equal(_dedup(t), t[[1, 3]])

    def test_conflicts(self):
        sparse = dict(status="ok", candidates=[dict(height_m=-10., line_delta_px=8.)])
        self.assertEqual(compare(sparse, 20., 6.5)["status"], "within_limits")
        self.assertEqual(compare(sparse, 20.01, 8.)["status"], "conflict")
        self.assertEqual(compare(sparse, -10., 9.51)["status"], "conflict")
        self.assertEqual(compare(sparse, None, 9.51)["status"], "other_unavailable")
        self.assertEqual(compare(dict(status="mixed_support"), 0., 0.)["status"], "sparse_unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shared", type=Path, default=SHARED)
    args, rest = parser.parse_known_args()
    SHARED = args.shared
    with single_cpu():
        unittest.main(argv=["test_transfer.py", *rest])
