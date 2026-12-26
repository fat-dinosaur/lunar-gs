"""Local E022 tests. Only generated arrays and affine projections, no camera or case IO."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_THREAD_LIMIT",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import inspect
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import bindings, solver
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from aperture_pair import bindings, solver

import aperture_pair as new
from aperture_pair import diagnostics
import eimmart_pair as old
from eimmart_pair import diagnostics as former

N = 129
MID = N//2
TOPS = (0, 51824)
SEED = 220053


def views(step, sample=2400.5, line=200.25):
    """Affine, exactly co-registered at height and bias zero. step in px per post."""
    grid = SimpleNamespace(radial=lambda e, s: (e, s))

    def camera(i):
        def project(ray, z, diagnostics=False):
            e, s = ray
            x = sample+e+(.5 if i == 0 else -.5)*z
            y = TOPS[i]+line+s*(step/1.5)
            return tuple(np.broadcast_arrays(x, y))
        return SimpleNamespace(grid=grid, project=project)
    return tuple(camera(i) for i in (0, 1))


def strips(constant=False):
    data = np.zeros((400, 5064), dtype=np.float32)
    if not constant:
        data[:] = np.random.default_rng(SEED).standard_normal(data.shape, dtype=np.float32)
    return new.native_strips(tuple(new.Strip(data, top) for top in TOPS))


def equal_arrays(a, b):
    np.testing.assert_array_equal(a, b, strict=True)


class Aperture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = SimpleNamespace(R=1737400., PIDS=old.PIDS, FRAME="MOON_ME_DE421")
        cls.identity = SimpleNamespace(check=lambda cams: None)
        cls.prior = old.solver.Solver(cls.rt, cls.identity)
        cls.orig = cls.prior.core
        cls.first_crop = staticmethod(cls.orig.volume.__globals__["cropped"])
        cls.after = solver.Solver(cls.rt, cls.identity)
        cls.full = cls.after.core
        cls.input = strips()

    def test_01_unchanged_api_and_sources(self):
        self.assertEqual(new.__all__, old.__all__)
        manifest = bindings.verify()
        self.assertEqual((len(manifest["sha256_lf"]), len(manifest["upstream_sha256_lf"])), (30, 2))
        self.assertEqual(new.ROOT, old.ROOT)
        for name in ("METHODS", "N", "PIDS", "SIX", "SPACING", "UPDATES",
                     "Strip", "orientation", "native_strips"):
            self.assertIs(getattr(old, name), getattr(new, name))
        for name in ("solve_pair", "independent_route", "sparse_witness", "build_views"):
            prev, curr = getattr(old, name), getattr(new, name)
            self.assertIsNot(prev.__globals__, curr.__globals__)
            self.assertIs(prev.__code__, curr.__code__)
            self.assertEqual(inspect.signature(prev), inspect.signature(curr))
        self.assertIs(solver.Solver.solve_pair, old.solver.Solver.solve_pair)
        self.assertIs(solver.Solver.sparse_witness, old.solver.Solver.sparse_witness)
        self.assertIs(solver._extend, old.solver._extend)
        self.assertIs(new.independent_route.__globals__["sparse_witness"], new.sparse_witness)
        self.assertIs(new.sparse_witness.__globals__["_production"], new._production)
        for name in ("motion_errors", "check_projection"):
            a, b = getattr(former, name), getattr(diagnostics, name)
            self.assertIs(a.__code__, b.__code__)
            self.assertIs(b.__globals__["_production"], new._production)
        for module, bound in ((new, self.after), (old, self.prior)):
            lookup = bindings._copy(module.__getattr__, _production=lambda: bound)
            self.assertIs(lookup("core"), bound.core)
            self.assertIs(lookup("rt"), self.rt)
        with self.assertRaises(ValueError):
            bindings.bind_dense(SimpleNamespace(**dict(vars(self.rt), R=1)))
        with self.assertRaisesRegex(ImportError, "changed E022 source"):
            bindings._read(bindings.HERE/"sources.json", "0"*64)

    def test_02_binding_isolation(self):
        self.assertIs(self.orig.volume.__globals__["cropped"], self.first_crop)
        self.assertIs(self.first_crop, self.orig.refine.__globals__["cropped"])
        self.assertIs(self.full.cropped, self.full.refine.__globals__["cropped"])
        self.assertIsNot(self.full.cropped, self.full.volume.__globals__["cropped"])
        self.assertIs(self.full.initial.__globals__["volume"], self.full.volume)
        self.assertIs(self.after.six.solve_pair.__globals__["core"], self.full)
        self.assertIs(self.prior.six.solve_pair.__globals__["core"], self.orig)
        self.assertIs(self.full.ranking.__globals__["peaks"], self.full.suppressed)
        self.assertIs(self.full.initial.__globals__["peaks"], self.full.peaks)
        for name, fn in vars(self.orig).items():
            if inspect.isfunction(fn):
                self.assertEqual(fn.__code__, getattr(self.full, name).__code__, name)
        # The construction's own original function survives unmodified inside
        # its private sibling's globals. Only the crop reference differs.
        scope = self.full.volume.__globals__
        src = scope["volume"]
        self.assertIsNot(src, self.full.volume)
        self.assertIs(src.__code__, self.full.volume.__code__)
        self.assertIs(src.__defaults__, self.full.volume.__defaults__)
        self.assertEqual([k for k in scope if scope[k] is not src.__globals__[k]], ["cropped"])
        self.assertEqual(self.full.HALO, 8)
        self.assertEqual(self.full.SPACING, 1.5)
        equal_arrays(self.full.LEVELS, np.arange(-80., 80.1, 2.))
        self.assertEqual((self.full.H_MIN, self.full.H_MAX), (-11000., 11000.))
        self.assertIs(solver.Solver.__init__.__code__, old.solver.Solver.__init__.__code__)
        self.assertIs(self.after.six.optimize.__globals__["check_pair"], self.identity.check)
        self.assertIs(self.prior.six.optimize.__globals__["check_pair"], self.identity.check)

    def test_03_rows_columns_and_failures(self):
        expanded = self.full.volume.__globals__["cropped"]
        for x, expected in ((2400.5,(2208,385)), (2401.5,(2210,385)),
                            (24.,(0,217)), (5023.,(4831,233))):
            args = views(2.5, x), self.input, 0., -23.5
            for i, (a, b) in enumerate(zip(self.orig.cropped(*args), expanded(*args), strict=True)):
                self.assertEqual((a.left, a.data.shape[1]), expected)
                self.assertEqual((b.top, b.left, b.data.shape), (TOPS[i], a.left, (400, expected[1])))
                self.assertEqual(a.top-TOPS[i], (36, 13)[i])
                self.assertTrue(np.shares_memory(b.data, self.input[i].data))
                dy = a.top-b.top
                equal_arrays(a.data, b.data[dy:dy+len(a.data)])
                lo, hi = max(0,24-b.left), max(0,5024-b.left)
                self.assertTrue(np.isnan(b.data[:, :lo]).all() and np.isnan(b.data[:, hi:]).all())
        for x, y in ((float("nan"), 120.), (2400., float("inf")), (6000., 15.), (30., -1000.)):
            for cut in (expanded, self.orig.cropped):
                with self.assertRaises(ValueError):
                    cut(views(1., x, y), self.input, 0., 0.)
        for data, top, left in ((self.input[0].data[1:],0,0), (self.input[0].data,0,1),
                                (self.input[0].data,51825,0)):
            with self.assertRaises(ValueError):
                new.native_strips((new.Strip(data, top, left), self.input[1]))

    def test_04_complete_support_and_hole(self):
        test = strips()
        test[0].data[200,2400] = np.nan
        args = views(2.5), test, 0., 0.
        before = self.orig.cropped(*args)
        after = self.full.volume.__globals__["cropped"](*args)
        for i, (a, b) in enumerate(zip(before, after, strict=True)):
            small, all_rows = a.filtered(.52,6.).data, b.filtered(.52,6.).data
            self.assertTrue(np.isnan(all_rows[:18]).all() and np.isnan(all_rows[-18:]).all())
            self.assertTrue(np.isnan(all_rows[:, :18]).all() and np.isnan(all_rows[:, -18:]).all())
            valid = np.isfinite(small)
            self.assertTrue(valid.any())
            dy = a.top-b.top
            equal_arrays(small[valid], all_rows[dy:dy+len(small)][valid])
            if i == 0:
                self.assertTrue(np.isnan(all_rows[182:219, 174:211]).all())
        cost, _ = self.full.volume(*args, levels=np.array([0.]))
        self.assertTrue(np.isnan(cost[0, MID, MID]))
        self.assertTrue(np.isfinite(cost[0, 0, MID]))
        for core in (self.orig, self.full):
            flat, _ = core.volume(views(2.5), strips(constant=True), 0., 0., levels=np.array([0.]))
            self.assertTrue(np.isnan(flat).all())
            tiny = np.indices((1, 19, 19))[1]*1.e-10
            self.assertTrue(np.isnan(core.patch_correlation(tiny, tiny, 17)).all())

    def test_05_search_is_unmodified(self):
        # Use the original full search axes, competitor filters and both photometric modes.
        for step in (1.5, 2.5):
            inputs = views(step), self.input
            before = self.orig.search(*inputs)
            after = self.full.search(*inputs)
            self.assertEqual(before, after)
            self.assertEqual(after["status"], "ok")
            self.assertIsNotNone(after["chosen"])
            self.assertIn("refined_challengers", after)
            print("row step",step,"identical search",after["status"],after["chosen"],flush=True)

    def test_06_dense_support(self):
        for step, count in ((1.5, N*N), (2.5, 101*N)):
            args = views(step), self.input, 0., 0.
            old_cost, old_local = self.orig.volume(*args)
            new_cost, new_local = self.full.volume(*args)
            self.assertEqual(old_cost.shape,(81,N,N))
            self.assertEqual([x.data.shape for x in old_local], [(329,385)]*2)
            self.assertEqual([x.data.shape for x in new_local], [(400,385)]*2)
            good = np.isfinite(old_cost)
            self.assertTrue(np.isfinite(new_cost).all())
            self.assertTrue(np.all(good.sum(axis=(1,2)) == count))
            diff = float(np.abs(old_cost[good]-new_cost[good]).max())
            self.assertLess(diff, 1.e-6)
            if step == 1.5:
                equal_arrays(old_cost, new_cost)
            print("row step",step,"finite central cost",int(good[40].sum()),
                  int(np.isfinite(new_cost[40]).sum()),"max overlap difference",diff,flush=True)

    def test_07_initial_comparison(self):
        for step in (1.5, 2.5):
            args = views(step), self.input, 0., 0.
            a = self.orig.initial(*args)
            b = self.full.initial(*args)
            if step == 1.5:
                self.assertEqual(set(a), set(b))
                for key in a:
                    equal_arrays(a[key], b[key])
            print("row step",step,"stereo finite",int(np.isfinite(a["stereo"]).sum()),
                  int(np.isfinite(b["stereo"]).sum()),"initial image finite",
                  int(np.isfinite(a["images"]).sum()),int(np.isfinite(b["images"]).sum()),flush=True)

    def test_08_plane_images(self):
        # Exploratory. Hold the plane fixed to isolate the second use of local.
        v = views(2.75)
        plane = self.orig.grid()[0]*.1
        def project(core):
            _, local = core.volume(v, self.input, 0., 0., levels=np.array([0.]))
            return core.plane_images(v, local, plane, 0.)
        a, b = project(self.orig), project(self.full)
        good = np.isfinite(a)
        self.assertTrue(np.isfinite(b).all())
        self.assertEqual(good.sum(), 2*119*N)
        equal_arrays(a[good], b[good])
        print("row step 2.75 fixed plane finite",int(good.sum()),int(b.size),flush=True)

    def test_09_aperture_limit(self):
        # Exploratory. Even the union across all 81 heights can be far too small.
        for core, rows in ((self.orig, 57), (self.full, 75)):
            cost, _ = core.volume(views(4.), self.input, 0., 0.)
            eligible = np.any(np.isfinite(cost), axis=0)
            self.assertEqual(eligible.sum(), rows*N)
            self.assertLess(eligible.sum(), 13313)
            print("row step 4.0 union", "old" if core is self.orig else "new",
                  int(eligible.sum()),flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
