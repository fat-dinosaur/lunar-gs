"""Synthetic sign, root, masking, seam and footprint controls. No sensor files."""
from pathlib import Path
import sys
import unittest

import numpy as np

from ortho_mosaic import (Scope, Tile, Mosaic, FRAME, R0, directions, enu_axes, disk_nodes,
                          regular_grid, footprint_enu, footprint, footprints)
from radial import (intersect, GROSS, SINGULAR, MULTIPLE, NODATA, NO_SUPPORT)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"05_算法代码/src"))
try:
    from lunargs import rectify
finally:
    sys.path.pop(0)

UP = np.ones(3)/np.sqrt(3.)
AREA = Scope("synthetic", "test", (44., 46., 34., 36.))


def tile(name, z, dr=0., shear=.1, scope=AREA):
    e = np.array([.8, .6])
    k = np.array([-.5*e, .5*e])+shear*np.array([-.6, .8])
    a = np.stack([np.column_stack([np.eye(2), d]) for d in k])
    pair = rectify.Pair.from_cameras(np.zeros((2, 2)), a)
    radius = R0-1900+dr
    model = dict(frame=FRAME, origin_m=radius*UP, radius_m=radius, reference_radius_m=R0,
                 axes=enu_axes(UP)*[1., -1., 1.])
    return Tile(name, scope, pair, model, z)


class RayTests(unittest.TestCase):
    def test_sheared_plane_against_independent_fixed_point(self):
        y, x = np.indices((64, 64))
        t = tile("a", .6+.02*(x-31.5)+.04*(y-31.5), shear=.2)
        d = regular_grid(UP, 9).reshape(-1, 3)
        q = Mosaic([t], ["a"]).query(d)
        target, r = rectify.surface_radius(t.pair, t.z_m, d, t.origin, t.axes, .6, 12, 12.)
        self.assertTrue(target.all() and q["ok"].all())
        np.testing.assert_allclose(q["nearest_m"], r-R0, atol=2.e-8, rtol=0)

    def test_unique_shared_boundary(self):
        z, flags = intersect(np.zeros((64, 64)), np.array([[31., 32.]]), np.array([[.2, -.1]]))
        self.assertEqual(flags[0], 0)
        self.assertAlmostEqual(z[0], 0.)

    def test_two_roots_inside_one_bilinear_cell(self):
        y, x = np.indices((64, 64))
        a, b = 2*(x-31.5), 2*(y-31.5)
        image = np.clip(a+.5*a*b-.08, -10., 10.)
        z, flags = intersect(image, np.array([[31.5, 31.5]]), np.array([[.5, .5]]))
        self.assertTrue(flags[0] & MULTIPLE and np.isnan(z[0]))

    def test_continuum_is_singular(self):
        x = np.indices((64, 64))[1]
        z, flags = intersect(np.clip(4.*(x-31), -12., 12.),
                             np.array([[31., 31.5]]), np.array([[.25, 0.]]))
        self.assertTrue(flags[0] & SINGULAR and np.isnan(z[0]))

    def test_hole_elsewhere_on_line_prevents_uniqueness(self):
        h = np.zeros((64, 64))
        h[31, 34] = np.nan
        z, flags = intersect(h, np.array([[31., 31.5]]), np.array([[.25, 0.]]))
        self.assertTrue(flags[0] & NODATA and np.isnan(z[0]))

    def test_zero_surfaces_do_not_drift(self):
        a = tile("a", np.full((64, 64), -2.), 2.)
        b = tile("b", np.full((64, 64), 3.), -3.)
        out = Mosaic([a, b], ["a", "b"]).query(UP[None])
        self.assertAlmostEqual(out["cosine_m"][0], -1900., places=7)
        self.assertAlmostEqual(out["spread_m"][0], 0., places=7)

    def test_deterministic_tie_and_flag_only(self):
        a = tile("a", np.zeros((64, 64)))
        b = tile("b", np.full((64, 64), 6.))
        outputs = [Mosaic(v, ["b", "a"]).query(UP[None]) for v in ([b, a], [a, b])]
        for x in outputs:
            self.assertTrue(x["ok"][0] and x["flags"][0] == GROSS)
            self.assertAlmostEqual(x["nearest_m"][0], -1900., places=7)
            self.assertAlmostEqual(x["cosine_m"][0], -1897., places=7)
        for field in outputs[0]:
            np.testing.assert_array_equal(outputs[0][field], outputs[1][field])

    def test_missing_not_replaced(self):
        a = tile("a", np.zeros((64, 64)))
        mask = np.zeros((64, 64), bool)
        mask[31, 31] = True
        for h in (None, np.ma.array(np.zeros_like(mask, float), mask=mask), np.full((64, 64), 13.)):
            q = Mosaic([a, tile("b", h)], ["a", "b"]).query(UP[None])
            self.assertTrue(q["flags"][0] & NODATA)
            self.assertTrue(np.isnan(q["nearest_m"][0]) and np.isnan(q["cosine_m"][0]))
            self.assertEqual((q["planned"][0], q["contributors"][0]), (2, 1))
        with self.assertRaises(ValueError):
            Mosaic([a], ["a", "b"])

    def test_cross_scope_and_bad_frame(self):
        a = tile("a", None)
        b = tile("b", None, scope=Scope("synthetic", "other", AREA.box_deg))
        with self.assertRaises(ValueError):
            Mosaic([a, b], ["a", "b"])
        with self.assertRaises(ValueError):
            Scope("holdout", "bad", AREA.box_deg)
        with self.assertRaises(ValueError):
            Tile("c", AREA, a.pair, {**a.model, "axes": enu_axes(UP)}, a.z_m)
        with self.assertRaises(ValueError):
            Mosaic([a], ["a"]).query(UP*2)
        with self.assertRaises(ValueError):
            Mosaic([a], ["a"]).query(np.array([1., 0., 0.]))

    def test_uniform_disk_moment_and_no_partial_use(self):
        nodes, w = disk_nodes(4., 4, 64)
        self.assertAlmostEqual(w.sum(), 1.)
        np.testing.assert_allclose((nodes**2).T @ w, [4., 4.], atol=1.e-12)
        m = Mosaic([tile("a", np.zeros((64, 64)))], ["a"])
        valid = footprint_enu(m, UP, nodes, w)
        self.assertTrue(valid["complete"])
        good = directions(UP, nodes)
        bad = directions(UP, nodes+[9., 7.])
        two = np.stack([good, bad])
        with self.assertRaises(ValueError):
            footprint(m, two, np.stack([w, w]))
        for weights in (w, np.stack([w, w])):
            first, second = footprints(m, two, weights)
            self.assertEqual(first, valid)
            self.assertTrue(0 < second["mass"] < 1 and second["flags"] & NO_SUPPORT)
            self.assertIsNone(second["cosine_m"])
            self.assertIsNone(second["nearest_m"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
