"""Synthetic only. Run this file directly with py312."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import 通用立体验证 as mb


def synthetic():
    return mb.Camera(1024, 792, 1130., 480.125, 567.8125, 359.25, 165., 87.6875)


def closure():
    """Reference from direct two separate perspective matrices in millimetres."""
    c = synthetic()
    xyz = np.array([[x, y, z] for x in (-44., 77., 121.) for y in (-31., 62.)
                    for z in (410., 1530., 3200., 8300.)])
    x, y, z = xyz.T
    left = np.column_stack([480.125+1130*x/z, 359.25+1130*y/z])
    right = np.column_stack([567.8125+1130*(x-165.)/z, left[:, 1]])
    raw = left[:, 0]-right[:, 0]
    if not raw.min() < 0 < raw.max():
        raise AssertionError("test must cover both signs")
    plans = [
        mb.PairGrid(c, mb.Warp(0, 0), mb.Warp(0, 0)),
        mb.PairGrid(c, mb.Warp(81, 10, .5, .25), mb.Warp(190, 19, .5, .25)),
        mb.PairGrid(c, mb.Warp(49.25, 20, 2., .75), mb.Warp(18, 3.5, 2., .75)),
        mb.center(c, dmax=0), mb.center(c, scale=.5, dmax=110.5, radius=4),
        mb.center(c, scale=1.25),
    ]
    px = 0.
    zrel = float(np.max(np.abs(mb.depth_m(c, raw)*1000/z-1.)))
    xyz_m = 0.
    for grid in plans:
        views = grid.project_m(xyz*.001)
        for i, (uv, t, expected) in enumerate(zip(views, (grid.left, grid.right), (left, right))):
            # Matrix form of the resize; do not use Warp to form the oracle.
            a = np.array([[t.sx, 0, (.5-t.x)*t.sx-.5],
                          [0, t.sy, (.5-t.y)*t.sy-.5], [0, 0, 1.]])
            m = a @ np.column_stack([expected, np.ones(len(z))]).T
            k = np.array([[1130, 0, (480.125, 567.8125)[i]], [0, 1130, 359.25], [0, 0, 1.]])
            px = max(px, np.max(abs(m[:2].T-uv)), np.max(abs(t.inverse(uv)-expected)),
                     np.max(abs(t.intrinsics(c, i)-a@k)))
        du, dv = (views[0]-views[1]).T
        px = max(px, np.max(abs(grid.to_output_d(raw)-du)), np.max(abs(grid.to_native_d(du)-raw)),
                 np.max(abs(grid.row_delta-dv)), np.max(abs(du+grid.offset-grid.left.sx*1130*165/z)))
        pred = grid.unproject_m(views[0], du)
        zrel = max(zrel, np.max(abs(pred[:, 2]*1000/z-1.)))
        xyz_m = max(xyz_m, np.max(abs(pred-xyz*.001)))
    return {"points": len(z), "layouts": len(plans), "max_px": float(px),
            "max_depth_relative": float(zrel), "max_xyz_component_m": float(xyz_m)}


class Checks(unittest.TestCase):
    def test_known_points(self):
        stats = closure()
        self.assertLessEqual(stats["max_px"], 1e-8)
        self.assertLessEqual(stats["max_depth_relative"], 1e-9)
        self.assertLessEqual(stats["max_xyz_component_m"], 1e-9)

    def test_negative_controls(self):
        c = synthetic()
        d = 1130*.165/1.53-c.delta
        self.assertAlmostEqual(mb.depth_m(c, d), 1.53)
        self.assertGreater(abs(1130*.165/d-1.53), .5)  # omitted offset
        self.assertGreater(abs(mb.depth_m(c, -d)-1.53), .5)  # reversed subtraction
        out = mb.center(c, scale=.5)
        self.assertAlmostEqual(1130*.165/out.to_output_d(d), 2*1.53)  # forgot f scale
        for v in (np.nan, np.inf, -c.delta, -c.delta-3):
            self.assertRaises(ValueError, mb.depth_m, c, v)
        self.assertRaises(ValueError, out.unproject_m, [1, 1], -2)
        self.assertRaises(ValueError, out.project_m, [1, 1, 0])
        self.assertRaises(ValueError, mb.PairGrid, c, mb.Warp(0, 0), mb.Warp(0, 0, .5, .5))
        self.assertRaises(ValueError, mb.center, c, size=(1025, 100))
        self.assertRaises(ValueError, mb.center, c, dmax=-.01)
        self.assertRaises(ValueError, mb.center, c, scale=0.)
        self.assertRaises(ValueError, mb.center, c, scale=.123)
        self.assertRaises(ValueError, mb.center, c, radius=-1)

    def test_domain_and_context(self):
        c = synthetic()
        compact = mb.center(c, dmax=0)
        guarded = mb.center(c, dmax=82.25, radius=3)
        wide = mb.center(c)
        for layout in [compact, guarded, wide]:
            x0, y0, x1, y1 = layout.core
            self.assertEqual((x1-x0, y1-y0), (512, 384))
            self.assertTrue(layout.masks()[:, y0:y1, x0:x1].all())
            self.assertEqual(layout.rig()["base"], .165)
            np.testing.assert_allclose(layout.left.intrinsics(c, 0),
                                       layout.right.intrinsics(c, 1), atol=1e-9, rtol=0)
            self.assertEqual(layout.left.inverse([x0, y0]).tolist(), [256, 204])
            np.testing.assert_allclose(layout.right_native([x0, y0], 82.25), [261.4375, 204])
            if layout is compact:
                self.assertLess(x0-82.25, 0.)
                self.assertEqual(layout.right_support([x0, y0], 82.25),
                                 {"native": True, "canvas": False, "via_canvas": False})
            else:
                self.assertGreaterEqual(x0-82.25, 0.)
                self.assertTrue(layout.right_support([x0, y0], 82.25)["via_canvas"])
        self.assertTrue(guarded.masks().all())
        self.assertFalse(wide.masks().all())
        self.assertEqual(wide.width, c.width+88)

    def test_viewer_corner_origin_and_rig(self):
        # Compare the linked viewer's default i+.5 convention with integer centers.
        from dataclasses import replace
        import importlib.util
        path = Path(__file__).resolve().parents[2]/"05_算法代码/ellipsoid_gs/field.py"
        spec = importlib.util.spec_from_file_location("r366_public_field", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cam = replace(synthetic(), first_center=.5)
        x, y, d = 394, 244, 52
        z = 1130*.165/(d+87.6875)
        ref = np.array([(x+.5-480.125)*z/1130, (y+.5-359.25)*z/1130, z])
        for scale in (.5, 1., 2.):
            grid = mb.center(cam, scale=scale, dmax=200, radius=3)
            q = grid.left.forward([x, y])
            dd = grid.to_output_d(d)
            got = grid.unproject_m(q, dd)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
            rig = mod.Rig(**grid.rig())
            np.testing.assert_allclose(rig.inverse(q[None], np.array([dd]))[0], ref, atol=1e-12, rtol=0)
            np.testing.assert_allclose(rig.project(ref[None])[0], q, atol=1e-10, rtol=0)
            alt = mb.center(synthetic(), scale=scale, dmax=200, radius=3)
            np.testing.assert_allclose(alt.unproject_m(q, dd)-got,
                                       [-.5*z/1130, -.5*z/1130, 0.], atol=1e-12, rtol=0)

    def test_strict_positive_weights(self):
        image = np.arange(3*4*3, dtype=np.uint8).reshape(3, 4, 3)
        mask = np.ones((3, 4), bool)
        mask[1, 2] = False
        rgb, ok = mb.bilinear(image, [1, 1.01, 3, 3.01, 0, -1, np.nan, np.inf],
                              [1, 1, 2, 2, 0, 0, 0, 0], mask)
        self.assertEqual(ok.tolist(), [True, False, True, False, True, False, False, False])
        np.testing.assert_array_equal(rgb[ok], image[[1, 2, 0], [1, 3, 0]])
        self.assertTrue(np.isnan(rgb[~ok]).all())
        self.assertRaises(ValueError, mb.bilinear, image, 1, 0, mask.astype(np.uint8))

    def test_right_edge_counterexample(self):
        # Right last virtual center maps beyond sensor although the original query is valid.
        c = mb.Camera(8, 3, 8., 3., 4.25, 1., 100., 1.25)
        g = mb.Layout(c, mb.Warp(2., 0), mb.Warp(3.25, 0), 5, 3, (0, 0, 5, 3))
        im = np.broadcast_to(np.arange(8, dtype=np.uint8)[None, :, None], (3, 8, 3))
        pair = mb.resample(g, [im, im])
        self.assertTrue(np.array_equal(pair.valid, g.masks()))
        self.assertFalse(pair.valid[1, 1, 4])
        self.assertEqual(g.right_support([4, 1], .5),
                         {"native": True, "canvas": True, "via_canvas": False})
        support = g.right_support([[4, 1], [4, 1], [4, 1]], [.125, .5, 1.])
        self.assertEqual(support["native"].tolist(), [False, True, True])
        self.assertEqual(support["via_canvas"].tolist(), [False, False, True])
        direct, valid = mb.bilinear(im, *g.right_native([4, 1], .5))
        self.assertTrue(valid)
        np.testing.assert_allclose(direct, 6.75)
        self.assertFalse(mb.bilinear(pair.rgb[1], 3.5, 1., pair.valid[1])[1])
        wrong = mb.PairGrid(c, g.left, mb.Warp(3., 0))
        d = wrong.to_output_d(-.75)
        self.assertAlmostEqual(d, .25)
        self.assertAlmostEqual(wrong.offset, .25)
        self.assertAlmostEqual(c.f*.1/d, 2*wrong.unproject_m([4, 1], d)[2])

    def test_resampled_ramp(self):
        c = mb.Camera(32, 24, 20., 14., 11.75, 8., 100., -2.25)
        g = mb.center(c, size=(16, 8), scale=.5, dmax=0)
        image = np.broadcast_to(np.arange(32, dtype=np.uint8)[None, :, None], (24, 32, 3))
        pair = mb.resample(g, [image, image])
        self.assertTrue(pair.valid.all())
        np.testing.assert_allclose(pair.rgb[0, 0, :, 0], 8.5+2*np.arange(8))
        np.testing.assert_allclose(pair.rgb[1, 0, :, 0], 6.25+2*np.arange(8))


if __name__ == "__main__":
    print(closure())
    unittest.main(verbosity=2)
