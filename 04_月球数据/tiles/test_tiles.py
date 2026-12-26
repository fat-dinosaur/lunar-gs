"""CPU negative controls. No orbit pool, external data or other site required."""
import math
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

import a11_tiles as tiles
from tile_checks import H, N, TileRejected, development_box, enforce, probes, support
from verify import centres


class TileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regions, cls.radio = tiles._contracts()
        cls.rows = centres()
        row = cls.rows[12]
        cls.lon, cls.lat, cls.r = (float(row[k]) for k in ("lon_deg", "lat_deg", "radius_m"))
        cls.pair = tiles.rectify.Pair.from_cameras(
            [[200., 200.], [230., 205.]],
            [[[2., 0., -.8], [0., 2., .1]], [[2., 0., .6], [0., 2., .1]]])
        cls.model = dict(origin_m=[1.e6, 1.e6, 0.], axes=np.diag([1., -1., 1.]),
                         pids=["a", "b"], bounds_px=[[[0., 0.], [500., 500.]]]*2)

    def test_grid_and_context(self):
        self.assertEqual(len(self.rows), 25)
        for row in self.rows:
            development_box(self.regions, float(row["lon_deg"]), float(row["lat_deg"]), self.r, 0.)
        with self.assertRaises(TileRejected):
            development_box(self.regions, self.lon, self.lat, self.r, 2000.)
        for invalid in (-1., math.inf, math.nan):
            with self.assertRaises(TileRejected):
                development_box(self.regions, self.lon, self.lat, self.r, invalid)

    def test_edge_touch_precedes_projection_and_dn(self):
        # Place synthetic masks just touching the box, away from the centre.
        _, east, _, north = development_box(self.regions, self.lon, self.lat, self.r, 0.)
        for role in ("holdout", "buffer", "diagnostic"):
            border = dict(name="synthetic", role=role, lon=[east, east+.01], lat=[north, north+.01])
            cam = Mock()
            reader = tiles._Reader([cam, cam], [], self.r, 0., self.regions+[border], self.radio, {})
            with patch.object(tiles, "_read_dn") as read, self.assertRaisesRegex(TileRejected, "excluded"):
                reader.read(self.lon, self.lat)
            cam.project.assert_not_called()
            read.assert_not_called()

    def test_unknown_and_duplicate_scene(self):
        pid = tiles.PLAN["pids"][0]
        for pids in [(pid,), (pid, pid), (pid, "unknown")]:
            with self.assertRaises(ValueError):
                tiles._scenes(pids)

    def test_prism_and_shear(self):
        points, radius, ring = probes(self.pair, self.pair.check(N, .6, H)["radius_m"])
        self.assertEqual(points.shape, (349, 3))
        self.assertLessEqual(radius, ring)
        self.assertLessEqual(np.linalg.norm(points[:, :2], axis=1).max(), ring+1.e-10)
        xyz = self.pair.local(points[-24:].reshape(2, 3, 4, 3))
        for i in (0, 1):
            uv = self.pair.uv(xyz[:, i+1], i, N, .6)
            np.testing.assert_allclose(np.abs(uv-31.5), 31.5, rtol=0, atol=1.e-10)
        crh = [[0., 0., -12.], [31.5, 31.5, 0.], [63., 63., 12.]]
        moon = tiles.grid_to_moon(self.pair, self.model, crh)
        np.testing.assert_allclose(tiles.moon_to_grid(self.pair, self.model, moon), crh,
                                   atol=1.e-8, rtol=0)

    def test_no_extrapolation(self):
        diag = {"validation_radius_m": 36}
        uv = tiles.native_from_esu(self.pair, self.model, diag, [0., 0., 0.])
        np.testing.assert_array_equal(uv, self.pair.b)
        for p in ([30., 21., 0.], [0., 0., H+.01], [0., 0., -H-.01], [0., math.nan, 0.]):
            with self.assertRaises(ValueError):
                tiles.native_from_esu(self.pair, self.model, diag, p)

    def test_halo_and_invalid_dn(self):
        cam = Mock(pid="test", span=(150, 500), nl=500)
        # Science columns contain the core but not its 18-pixel halo.
        with self.assertRaisesRegex(TileRejected, "support_outside_cdr"):
            support(cam, self.pair, 0, np.zeros(3), np.eye(3))
        cam.ray.assert_not_called()
        meta = {"VALID_MINIMUM": "-32752", "SCALING_FACTOR": "1"}
        dn = np.array([[-32768]], dtype="<i2")
        with patch.object(tiles, "_read_dn", return_value=dn), self.assertRaisesRegex(
                TileRejected, "invalid_dn"):
            tiles._image((Path("test.IMG"), meta, 0, 1), ([0, 0, 1, 1], 0.),
                         self.pair, 0, self.radio)

    def test_guard_and_finite_checks(self):
        limits = dict(affine_px=.08, inverse_dz_m=.08, ray_dz_m=.08, ray_gap_m=.08,
                      closure_gap_m=.001, closure_3d_m=.001, reproject_px=.001, pixel_cycle_px=.001)
        enforce(limits)
        for name, bound in limits.items():
            for value in (bound+1.e-8, math.nan, math.inf):
                with self.assertRaisesRegex(TileRejected, "geometry_limit"):
                    enforce({**limits, name: value})


if __name__ == "__main__":
    unittest.main()
