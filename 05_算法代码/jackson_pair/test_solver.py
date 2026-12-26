"""Small artificial contract and rejection tests. No kernel pool or data access."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jackson_pair import METHODS, N, PIDS, SIX, Strip, native_strips, orientation
from jackson_pair.bindings import ADDED, LOCK, _source, bind_dense
from jackson_pair.solver import _extend, distinct_rivals
from jackson_pair.synthetic import Cameras, Runtime, SYNTHETIC, setup, strips


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver, cls.cams = setup()
        cls.core = cls.solver.core

    def test_namespace_and_source_isolation(self):
        for name in LOCK["sha256_lf"]:
            _source(name)
        self.assertEqual(PIDS, ("M1112885551RC", "M1112899753RC"))
        self.assertEqual(METHODS, ("plane", "stereo", "prior", "gs", "inverse", "joint",
                                   "traditional", "p_direct", "p_gs", "p_inverse"))
        self.assertEqual(self.core.METHODS, SIX)
        second = bind_dense(type("Other", (Runtime,), {}))
        self.assertIsNot(second.ranking.__globals__, self.core.ranking.__globals__)
        self.assertIs(second.ranking.__globals__["peaks"], second.suppressed)
        self.assertIs(self.core.initial.__globals__["peaks"], self.core.peaks)
        self.assertIs(self.core.Grid.__init__.__globals__["orbit"], Runtime)
        for key, value in (("R", 1), ("FRAME", "other"), ("PIDS", PIDS[::-1])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bind_dense(type("Bad", (Runtime,), {key: value}))

    def test_identity(self):
        SYNTHETIC.check(self.cams)
        for key, value in (("pid", PIDS[0]), ("pitch", .007), ("id", -85600),
                           ("span", (0, 5024)), ("ns", 5065), ("nl", 52225),
                           ("period", np.nan), ("period", .00100001)):
            cams = Cameras()
            setattr(cams[PIDS[1]], key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                SYNTHETIC.check(cams)
        for key, value in (("file", "old.bc"), ("margin_s", -.001), ("margin_s", np.nan)):
            cams = Cameras()
            cams.coverage[PIDS[0]]["-85000"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                SYNTHETIC.check(cams)
        for bad in ("order", "coverage", "inactive"):
            cams = Cameras()
            if bad == "order":
                cams[PIDS[0]] = cams.pop(PIDS[0])
            if bad == "coverage":
                del cams.coverage[PIDS[0]]["-85"]
            if bad == "inactive":
                cams.model = SimpleNamespace(sp=SimpleNamespace(ktotal=lambda kind: 0))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SYNTHETIC.check(cams)

    def test_native_and_sign(self):
        values = np.broadcast_to(np.arange(400, dtype=np.float32)[:, None], (400, 5064))
        st = Strip(values, 51824)
        a, b = native_strips((Strip(values, 0), st))
        self.assertTrue(np.isnan(a.data[:, :24]).all() and np.isnan(a.data[:, 5024:]).all())
        self.assertTrue(np.isfinite(values).all())
        x = np.array([23.7, 24.4, 5022.5, 5023.6])
        np.testing.assert_equal(b.sample((x, 51829.), -1.5), [np.nan, 3.5, 3.5, np.nan])
        for invalid in (Strip(values, -1), Strip(values, 51825), Strip(values, False),
                        Strip(values, 1.5), Strip(values, 0, 1), Strip(values[1:], 0),
                        Strip(np.ma.array(values), 0), Strip(values.astype(int), 0)):
            with self.assertRaises(ValueError):
                native_strips((invalid, st))
        with self.assertRaises(ValueError):
            native_strips((st,))

    def test_location_and_row_span(self):
        a, b = strips(self.cams, empty=True)
        for ll in [(False, 0.), (np.inf, 0.), (0., 90.), (0., -90.), (0., np.nan)]:
            with self.assertRaises(ValueError):
                self.solver.build_views(self.cams, *ll, (a, b))
        # Force the second central line to be near the first edge of its strip.
        shifted = (a, Strip(b.data, b.top+190))
        for view in self.solver.build_views(self.cams, 0., 0., shifted):
            self.assertEqual((view.first, view.last), (view.cam.base-431, view.cam.base+431))

    def test_grid_search_and_competition(self):
        c = self.core
        east, south = c.grid()
        self.assertEqual(east.shape, (129, 129))
        np.testing.assert_equal(east[0], np.arange(-96., 96.01, 1.5))
        np.testing.assert_equal(south, east.T)
        hh, bb = c.axes(False)
        np.testing.assert_equal(hh, np.r_[-11000., np.arange(-10992., 10993., 16.), 11000.])
        np.testing.assert_equal(bb, np.arange(-36., 36.1, 3.))
        np.testing.assert_equal(c.LEVELS, np.arange(-80., 80.1, 2.))
        q = dict(height_m=0., bias_px=0., score=.9)
        self.assertEqual(c.veto(q, [c.Peak(20., 3., .899)]), ("unresolved_competition", None))
        self.assertEqual(c.veto(q, [None, c.Peak(20.01, 0., .826)])[0], "local_competitor")
        self.assertEqual(c.veto(q, [c.Peak(0., 3.01, .824)])[0], "ok")
        p1, p2 = dict(q, height_m=22., score=.78), dict(q, height_m=23., score=.77)
        self.assertEqual(distinct_rivals(q, [None, q, p2, p1]), [p1])
        mode = dict(status="ok", refined=[q, p1])
        for key, delta in (("height_m", 40.), ("bias_px", 4.)):
            for offset, status in ((0., "ok"), (.001, "conflict")):
                photo = dict(mode, refined=[dict(q, **{key: delta+offset}), p2])
                self.assertEqual(c.select(photo, mode)[0], status)
        self.assertEqual(c.select(mode, dict(mode, refined=[q]))[0], "no_competitor")

    def test_ties_and_no_neighbour_fill(self):
        cost = np.zeros((81, 1, 3))
        cost[40, 0, :] = .8
        cost[41, 0, 1] = .8
        cost[42, 0, 2] = .79
        np.testing.assert_allclose(self.core.peaks(cost)[2], [[.8, 0., .01]])
        use = np.zeros((5, 5), bool)
        use[:3, :] = True
        z = np.zeros_like(use, float)
        self.assertFalse(np.isfinite(self.core.distinct_neighbors(z, use)).any())
        use[3, 3] = True
        self.assertTrue(np.isfinite(self.core.distinct_neighbors(z, use)[2, 2]))
        self.assertTrue(np.isnan(self.core.distinct_neighbors(z, use)[0, 0]))

    def test_common_intersection(self):
        z = np.zeros((N, N))
        common = np.ones_like(z, bool)
        common[1, 1] = False
        old = dict({k: z.copy() for k in SIX}, common=common,
                   slopes=np.array([[.8, 0.], [0., 0.]]), images=np.stack((z, z)))
        vals = {k: z.copy() for k in ADDED}
        vals["traditional"][:, :64] = 2.5  # reversed triangle
        vals["p_inverse"][3, -1] = .5  # exit
        vals["p_gs"][5, 5] = np.nan
        direct = vals.pop("p_direct")
        direct[6, 6] = np.nan
        def fake(*args, **kwargs):
            self.assertEqual(kwargs, {"gsd_m": 1.5})
            for arg, key in zip(args, ("images", "plane", "stereo", "prior", "gs",
                                       "inverse", "slopes"), strict=True):
                self.assertIs(arg, old[key])
            return dict(vals, diagnostics={"p_direct": direct, "ignored": ~common})
        extra = SimpleNamespace(refine=fake)
        out = _extend(self.core, extra, old)
        expected = common.copy()
        expected[:, 63:65] = False
        expected[3, -1] = expected[5, 5] = expected[6, 6] = False
        np.testing.assert_equal(out["common"], expected)
        for key in ADDED:
            standalone = orientation(out[key], old["plane"], old["slopes"])
            np.testing.assert_equal(out[key+"_inside"], standalone)
        np.testing.assert_equal(out["common6"], common)
        self.assertEqual(common.sum(), N*N-1)
        self.assertFalse(np.shares_memory(out["common6"], out["common"]))
        self.assertTrue(np.isnan(out["p_direct"][6, 6]))
        for bad in (np.inf, 2.51):
            vals["p_gs"][5, 5] = bad
            with self.assertRaises(ValueError):
                _extend(self.core, extra, old)
        vals["p_gs"][5, 5] = 0.
        old["stereo"][2, 2] = np.nan
        with self.assertRaises(ValueError):
            _extend(self.core, extra, old)

    def test_chart_cross_terms_and_singularity(self):
        e, s = self.core.grid()
        tilt = np.array([.13, -.07])
        plane = -870.+tilt[0]*e+tilt[1]*s
        a = np.array([[.8, -.24], [.17, 1.1]])
        pairs = (np.array([-.19, .041]), np.array([.21, -.055]))

        def camera(matrix, h):
            def project(ray, z, diagnostics=False):
                return tuple(matrix[k, 0]*ray[0]+matrix[k, 1]*ray[1]+h[k]*z for k in (0, 1))
            return SimpleNamespace(grid=SimpleNamespace(radial=lambda x, y: (x, y)), project=project)

        slopes = self.core.geometry_motion([camera(a, h) for h in pairs], plane)
        for g, h in zip(slopes, pairs):
            correct = np.linalg.solve(a+np.outer(h, tilt), h)
            np.testing.assert_allclose(g, np.broadcast_to(correct, g.shape), atol=1.e-11)
        with self.assertRaisesRegex(ValueError, "singular_plane"):
            self.core.geometry_motion([camera(0*a, h) for h in pairs], plane)

    def test_dim_scene_holes_and_heights(self):
        e, s = self.core.grid()
        plane = -703.+.02*e-.01*s
        residual = .5*np.sin(.36*e)+np.cos(.2*s)
        residual[58:69, 64:72] = np.nan
        dim = .025+.002*np.cos(.3*e+.4*s)+.001*np.sin(.7*s)
        images = np.stack((dim, .8*dim+.002))
        images[0, 25:33, 23:32] = np.nan
        slopes = np.broadcast_to(np.array([[-.19, .041], [.21, -.055]])[:, None, None, :],
                                 (2, N, N, 2)).copy()
        old = self.solver.six.optimize(dict(images=images, slopes=slopes, plane=plane,
                                       residual_init_m=residual, stereo=plane+residual))
        ten = _extend(self.core, self.solver.extra, old)
        self.assertTrue(ten["common"].any())
        self.assertFalse(ten["common"][64, 64])
        self.assertFalse((ten["common"] & ~old["common"]).any())
        for key in METHODS[1:]:
            np.testing.assert_equal(np.isfinite(ten[key]), np.isfinite(residual))
            self.assertLessEqual(np.nanmax(abs(ten[key]-ten["stereo"])), 2.501)
            self.assertTrue(ten[key+"_inside"][ten["common"]].all())

    def test_refusals(self):
        args = self.cams, 0., 0., strips(self.cams, empty=True)
        result, maps = self.solver.solve_pair(*args)
        self.assertEqual((result["status"], maps), ("no_overlap", {}))
        for limits, code in (([], "empty_bounds"), ([[-2000, 2000]], "insufficient_valid_pixels")):
            check = self.solver.sparse_witness(*args, limits)
            self.assertEqual((check["status"], check["comparison"]), (code, "unavailable"))

    def test_negative_bias(self):
        native = strips(self.cams, height=-73., bias=-5.5)
        result, maps = self.solver.solve_pair(self.cams, 0., 0., native)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["chosen"]["height_m"], -73., delta=.5)
        self.assertAlmostEqual(result["chosen"]["bias_px"], -5.5, delta=.2)
        self.assertTrue(maps["common"].any())
        self.assertFalse((maps["common"] & ~maps["common6"]).any())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
