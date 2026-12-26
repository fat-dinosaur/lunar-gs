"""Synthetic tests. Run from 05_算法代码 using -m eimmart_pair.test_solver."""
import inspect
from types import SimpleNamespace
import unittest

import numpy as np

import jackson_pair as original
from jackson_pair import bindings as old_bindings
from . import (METHODS, N, PIDS, SIX, SPACING, Strip, build_views, independent_route,
               native_strips, orientation, solve_pair, sparse_witness)
from .bindings import ADDED, LOCK, _source, bind_dense
from .solver import _extend, _filename
from .synthetic import FAKE, Runtime, cameras, setup, strips


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver, cls.cams = setup()
        cls.core = cls.solver.core

    def test_public_surface(self):
        self.assertEqual(PIDS, ("M1098408548RC", "M1098422839RC"))
        self.assertEqual(METHODS, ("plane", "stereo", "prior", "gs", "inverse", "joint",
                                   "traditional", "p_direct", "p_gs", "p_inverse"))
        self.assertEqual((N, SPACING, SIX), (129, 1.5, METHODS[:6]))
        for fn in (build_views, solve_pair, sparse_witness, independent_route,
                   native_strips, orientation, Strip):
            other = getattr(original, fn.__name__)
            self.assertEqual(inspect.signature(fn), inspect.signature(other))
            self.assertIsNot(fn, other)
        self.assertEqual(original.PIDS, ("M1112885551RC", "M1112899753RC"))
        self.assertIs(self.core.Grid.__init__.__globals__["orbit"], Runtime)
        self.assertIs(self.core.ranking.__globals__["peaks"], self.core.suppressed)
        self.assertIs(self.core.initial.__globals__["peaks"], self.core.peaks)
        for key, value in (("R", 1), ("FRAME", "other"), ("PIDS", original.PIDS)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bind_dense(type("Bad", (Runtime,), {key: value}))

    def test_source_and_calculation_identity(self):
        pins = LOCK["sha256_lf"]
        self.assertEqual(len(pins), 23)
        for k in pins:
            _source(k)
        for k, h in old_bindings.LOCK["sha256_lf"].items():
            self.assertEqual(pins[k], h)
        for fn in (solve_pair, independent_route, sparse_witness, orientation, native_strips,
                   _extend, type(self.solver).solve_pair, type(self.solver).sparse_witness):
            old = getattr(original.solver.Solver if "." in fn.__qualname__
                          else original.solver if fn is _extend else original, fn.__name__)
            self.assertEqual(fn.__code__, old.__code__, fn.__name__)

    def test_epoch_and_order(self):
        FAKE.check(self.cams)
        for i in range(2):
            p = PIDS[i]
            for key, value in (("id", -85600), ("pid", PIDS[1-i]), ("pitch", .007),
                               ("period", np.nan), ("period", .001001), ("nl", 52223),
                               ("span", (0, 5024)), ("ns", 5065)):
                c = cameras()
                setattr(c[p], key, value)
                with self.subTest(pid=p, key=key), self.assertRaises(ValueError):
                    FAKE.check(c)
            for key, value in (("file", f"bus{1-i}"), ("margin_s", -.01), ("margin_s", np.nan)):
                c = cameras()
                c.coverage[p]["-85000"][key] = value
                with self.subTest(pid=p, key=key), self.assertRaises(ValueError):
                    FAKE.check(c)
        for malformed in (("a",), ("a", "b", "c"), "", None, (None, "b")):
            with self.assertRaises(ValueError):
                _filename(malformed, PIDS[0])
        c = cameras()
        c[PIDS[0]] = c.pop(PIDS[0])
        with self.assertRaises(ValueError):
            FAKE.check(c)
        with self.assertRaises(ValueError):
            FAKE.check(cameras(reference=True))

    def test_grid_and_competition(self):
        east, south = self.core.grid()
        np.testing.assert_equal(east[0], np.arange(-96., 96.01, 1.5))
        np.testing.assert_equal(south, east.T)
        hh, bb = self.core.axes(False)
        np.testing.assert_equal(hh, np.r_[-11000., np.arange(-10992., 10993., 16.), 11000.])
        np.testing.assert_equal(bb, np.arange(-36., 36.1, 3.))
        np.testing.assert_equal(self.core.LEVELS, np.arange(-80., 80.1, 2.))
        q = dict(height_m=0., bias_px=0., score=.9)
        veto, peak = self.core.veto, self.core.Peak
        self.assertEqual(veto(q, [peak(20., 3., .899)])[0], "unresolved_competition")
        self.assertEqual(veto(q, [peak(20.01, 0., .826)])[0], "local_competitor")
        self.assertEqual(veto(q, [peak(0., 3.01, .824)])[0], "ok")

    def test_rows_and_origin(self):
        z = np.broadcast_to(np.arange(400, dtype=np.float32)[:, None], (400, 5064))
        st = Strip(z, 51824)
        a, b = native_strips((Strip(z, 0), st))
        self.assertTrue(np.isnan(a.data[:, :24]).all() and np.isnan(a.data[:, 5024:]).all())
        np.testing.assert_equal(b.sample((np.array([23.7, 24.4, 5022.5, 5023.6]), 51829.), -1.5),
                                [np.nan, 3.5, 3.5, np.nan])
        for bad in (Strip(z, 51825), Strip(z, -1), Strip(z, True), Strip(z, 0, 1), Strip(z[1:], 0)):
            with self.assertRaises(ValueError):
                native_strips((bad, st))
        for lon, lat in ((False, 0.), (np.inf, 0.), (0., 90.), (0., np.nan)):
            with self.assertRaises(ValueError):
                self.solver.build_views(self.cams, lon, lat, (a, b))

    def test_mask_shrinks_without_changing_six(self):
        z = np.zeros((N, N))
        start = np.ones_like(z, bool)
        start[8, 8] = False
        base = dict({k: z.copy() for k in SIX}, common=start.copy(),
                    slopes=np.array([[.8, 0.], [0., 0.]]), images=np.stack((z, z)))
        new = {k: z.copy() for k in ADDED}
        new["traditional"][:, :64] = 2.5
        new["p_gs"][2, 3] = np.nan
        new["p_inverse"][4, -1] = .5
        new["p_direct"][5, 6] = np.nan

        def fake(*args, **kwargs):
            self.assertEqual(kwargs, {"gsd_m": 1.5})
            return dict(new, diagnostics={"p_direct": new["p_direct"]})

        output = _extend(self.core, SimpleNamespace(refine=fake), base)
        np.testing.assert_equal(output["common6"], start)
        np.testing.assert_equal(base["common"], start)
        expected = start.copy()
        expected[:, 63:65] = False
        expected[2, 3] = expected[4, -1] = expected[5, 6] = False
        np.testing.assert_equal(output["common"], expected)
        new["p_gs"][2, 3] = 2.51
        with self.assertRaises(ValueError):
            _extend(self.core, SimpleNamespace(refine=fake), base)

    def test_failures_retained(self):
        args = self.cams, 0., 0., strips(self.cams, empty=True)
        result, maps = self.solver.solve_pair(*args)
        self.assertEqual((result["status"], maps), ("no_overlap", {}))
        for b, code in (([], "empty_bounds"), ([[-11000., 11000.]], "insufficient_valid_pixels")):
            r = self.solver.sparse_witness(*args, b)
            self.assertEqual((r["status"], r["comparison"]), (code, "unavailable"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
