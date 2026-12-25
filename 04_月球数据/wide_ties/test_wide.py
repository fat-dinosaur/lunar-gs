"""Deterministic failure, sign, coordinate and local support checks, no image files."""
import unittest
from wide_match import match_strips, np, single_cpu
from wide_rays import local_height, triangulate_matches
from synthetic import Camera, truth


def exact(delta=18):
    cams = [Camera(i, 300, 5000) for i in range(2)]
    case = ["test", 300, 5000, -2500, delta, "normal"]
    xy = np.array([[x, y] for x in range(1600, 3601, 100) for y in (100, 150, 200)])
    uv1, z = truth(case, cams, xy)
    return dict(status="ok", ties=np.column_stack([xy, uv1, np.ones(len(xy))])), cams, z


class WideTest(unittest.TestCase):
    def test_known_3d_and_signed_offset(self):
        for d in (-24, 0, 24):
            m, cams, z = exact(d)
            m["ties"][:, :4] -= [101, 10, 53, 4]
            ans = triangulate_matches(m, *cams, ((101, 10), (53, 4)), radius_m=None)
            self.assertEqual(ans["status"], "ok")
            self.assertAlmostEqual(ans["delta_px"], d, places=6)
            np.testing.assert_allclose(ans["points"][:, 4], z, atol=1e-5)
            self.assertLess(ans["gap_med_m"], 1.e-6)

    def test_reverse_sign(self):
        m, cams, z = exact()
        m["ties"] = m["ties"][:, [2, 3, 0, 1, 4]]
        ans = triangulate_matches(m, *cams[::-1], radius_m=None)
        self.assertAlmostEqual(ans["delta_px"], -18., places=6)
        np.testing.assert_allclose(ans["points"][:, 4], z, atol=1e-5)

    def test_parallel_and_invalid_offsets(self):
        m, cams, _ = exact()
        ans = triangulate_matches(m, cams[0], cams[0], radius_m=None)
        self.assertEqual(ans["status"], "poor_ray_geometry")
        m, cams, _ = exact(40)
        self.assertEqual(triangulate_matches(m, *cams)["status"], "line_out_of_range")
        m, cams, _ = exact(0)
        m["ties"][m["ties"][:, 0] >= 2600, 3] += 8.
        ans = triangulate_matches(m, *cams)
        self.assertEqual(ans["status"], "inconsistent_halves")
        self.assertEqual(len(ans["points"]), 0)

    def test_outliers(self):
        m, cams, z = exact()
        m["ties"][::5, 3] += 12.
        ans = triangulate_matches(m, *cams, radius_m=None)
        self.assertEqual(ans["status"], "ok")
        self.assertEqual(len(ans["points"]), len(z)-len(z[::5]))
        self.assertAlmostEqual(ans["delta_px"], 18., places=6)

    def test_masks_and_shapes(self):
        a = np.full((160, 3000), np.nan)
        valid = np.isfinite(a)
        ans = match_strips(a, a, valid, valid)
        self.assertEqual(ans["ties"].shape, (0, 5))
        self.assertEqual(triangulate_matches(ans, None, None)["status"], "no_features")
        with self.assertRaises(ValueError):
            match_strips(a, a, valid[:-1], valid)
        with self.assertRaises(ValueError):
            match_strips(a, a, a, a)

    def test_local_plane(self):
        m, cams, _ = exact()
        ans = triangulate_matches(m, *cams, radius_m=None)
        x, y = m["ties"][:, :2].T
        ans["points"][:, 4] = 500+.2*x-.3*y
        self.assertAlmostEqual(local_height(m, ans, 2600, 150)["height_m"], 975.)
        self.assertEqual(local_height(m, ans, 2600, 80)["status"], "outside_hull")
        self.assertEqual(local_height(m, ans, 100, 100)["status"], "few_neighbors")
        ans["points"][1::2, 4] += 200.
        original = local_height(m, ans, 2600, 150)
        self.assertEqual(original["status"], "ok")
        self.assertGreater(abs(original["height_m"]-975.), 150.)
        self.assertLess(original["nmad_m"], 1.e-7)
        self.assertEqual(local_height(m, ans, 2600, 150, guard=True)["status"], "mixed_support")
        ans["points"][:, 4] = 500+.2*x-.3*y+np.where(x == 2600, 0., np.where(y == 150, 50., -50.))
        self.assertEqual(local_height(m, ans, 2600, 150)["status"], "large_scatter")


if __name__ == "__main__":
    with single_cpu():
        unittest.main()
