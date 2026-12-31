"""R384 synthetic checks. No file inputs except committed code. Never calls SGBM."""
import ast
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GS = ROOT/"05_算法代码/ellipsoid_gs"
sys.path.insert(0, str(ROOT/"04_月球数据"))
from 通用立体验证 import rig78 as r
from 通用立体验证 import rig78_support as s


def pure(module):
    spec = importlib.util.spec_from_file_location("test_"+module, GS/(module+".py"))
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def standalone(src, name, cls=None):
    """Compile one pure function, without importing a trainer or any backend."""
    tree = ast.parse(src.read_text("utf8"))
    scope = tree if not cls else next(q for q in tree.body if isinstance(q, ast.ClassDef) and q.name == cls)
    fn = next(q for q in scope.body if isinstance(q, ast.FunctionDef) and q.name == name)
    assert not fn.decorator_list
    env = {"np": np, "torch": SimpleNamespace(stack=np.stack)}
    exec(compile(ast.Module([fn], type_ignores=[]), src.name, "exec"), env)
    return env[name]


class Coordinates:
    def __init__(self, q):
        self.q = q

    def unbind(self, axis):
        assert axis == 1
        return self.q.T


rig_type = pure("field").Rig
design = pure("orbit75").design
matrix = standalone(ROOT/"05_算法代码/stereo_gs/render41.py", "matrix")
decode_xyz = standalone(GS/"train_core.py", "xyz", "Model")


def report():
    # Independent two-eye pinholes with centres in mm and top-left corner as origin.
    f, B = 4161.221, 176.252
    x, y, z = np.array([(x, y, z) for x in (-.028, .016) for y in (-.013, .015)
                        for z in (.7, 1.25, 1.85, 2.75, 4., 9., 15., 21.)]).T * 1000.
    xyz_m = np.column_stack([x, y, z])/1000.
    u = f*x/z+1445.577-.5
    v = f*y/z+984.686-.5
    ur = f*(x-B)/z+1654.636-.5
    q = np.column_stack([u, v, u-ur])
    assert np.any(q[:, 2] < 0) and np.any(q[:, 2] > 0)
    errors = []
    rel = []
    for n in (1, 4):
        chart = r.LENS.parameter(n)
        k = rig_type(**asdict(chart))
        p = r.virtual(q, n=n)
        errors.extend([r.native(p, n=n)-q, k.project(xyz_m)-p[:, :2]])
        xyz = k.inverse(p[:, :2], p[:, 2])
        old = decode_xyz(SimpleNamespace(k=k, p=Coordinates(p)))
        for back in (xyz, old, chart.xyz(p[:, :2], p[:, 2])):
            rel.append(back[:, 2]/xyz_m[:, 2]-1.)
            np.testing.assert_allclose(back, xyz_m, atol=1.e-10, rtol=0)
        for i, shift in enumerate((0., k.base)):
            left_or_right = np.column_stack([p[:, 0]-i*p[:, 2], p[:, 1]])
            errors.append(chart.project(xyz_m, i)-left_or_right)
            # Existing CPU matrix expression, then independently undo the rasterizer NDC map.
            view, clip, _, _ = matrix(k, shift)
            np.testing.assert_allclose(view[:3, 3], [-shift, 0, 0], rtol=0, atol=1e-13)
            coord = np.column_stack((xyz_m, np.ones(len(q)))) @ clip.T
            screen = (coord[:, :2]/coord[:, 3:]+1)*[k.width/2, k.height/2]-.5
            errors.append(screen-left_or_right)
        # Screen derivatives defining projected (uL,uR,v) in old code.
        jac, clipped = design(xyz_m, asdict(chart))
        assert not clipped.any()
        np.testing.assert_allclose(n*jac[:, 1, 0], f/xyz_m[:, 2], rtol=1e-13, atol=1e-10)
    return {"points": len(q), "chart_factors": [1, 4],
            "max_px": float(max(np.abs(e).max() for e in errors)),
            "max_z_relative": float(max(np.abs(e).max() for e in rel))}


class Synthetic(unittest.TestCase):
    def test_pinhole(self):
        x = report()
        self.assertLess(x["max_px"], 1e-8)
        self.assertLess(x["max_z_relative"], 1e-9)

    def test_wrong_scale_projects_back(self):
        k = r.LENS
        u = np.array([[1450., 150.]])
        D = np.array([450.])
        wrong = replace(k, base=k.base*1000.)
        xyz = k.xyz(u, D)
        bad = wrong.xyz(u, D)
        self.assertAlmostEqual(bad[0, 2]/xyz[0, 2], 1000.)
        # Self-consistency alone cannot discover this. A known metric point can.
        for eye in (0, 1):
            np.testing.assert_allclose(k.project(xyz, eye), wrong.project(bad, eye), atol=1e-10)
        self.assertGreater(abs(k.project(bad, 1)[0, 0]-k.project(xyz, 1)[0, 0]), 400.)
        badk = replace(k, cx=k.cx+.5, cy=k.cy+.5)
        np.testing.assert_allclose(badk.project(xyz, 0)-u, .5, atol=1e-10)
        self.assertGreater(abs(k.xyz(u, D-r.DELTA)[0, 2]-xyz[0, 2]), 1.)
        self.assertGreater(abs(k.xyz(u, D-2*r.DELTA)[0, 2]-xyz[0, 2]), 10.)
        self.assertRaises(ValueError, k.xyz, u, 0.)
        self.assertGreater(abs(k.xyz(u, D.clip(48, 396))[0, 2]-xyz[0, 2]), .2)

    def test_guards(self):
        k = r.LENS
        self.assertEqual((r.AX, k.width, k.height), (-210, 3312, 432))
        for c in (-178., -.01, 120., 510.25, 2500.):
            offset, width = r.interval(0, 511, c)
            self.assertLessEqual(offset, 0)
            self.assertGreaterEqual(offset+width, 512)
            self.assertLessEqual(max(abs(c-offset), abs(c-offset-width+1)), .65*width)
        xyz = k.xyz(np.array([[1394., 164.]]), [396.])
        narrow = replace(k, width=908, height=384, cx=657.077, cy=182.186)
        np.testing.assert_allclose(narrow.project(xyz, 1)[0, 0], 0., atol=1e-9)
        self.assertTrue(design(xyz, asdict(narrow))[1][0])
        self.assertFalse(design(xyz, asdict(k))[1][0])
        self.assertTrue(k.guarded([[0, 0], [k.width-1, k.height-1]]).all())
        # All extrema of the frozen raw search, plus the planned probes.
        for u in (1184, 1695):
            for d in (-209., 1166.):
                self.assertTrue(0 <= u-d-6 <= u-d+6 < r.W)
                self.assertTrue(0 <= u-r.AX-(d+r.DELTA)-6 < r.VW)

    def test_invalid_and_collision(self):
        d, s0 = s.decode(np.array([-3360, -3344, 0, 16*1166, 16*1167], dtype=np.int16))
        self.assertEqual(s0.tolist(), [1, 0, 0, 0, 2])
        self.assertTrue(np.isnan(d[[0, 4]]).all())
        self.assertGreater(d[1]+r.DELTA, 0.)
        # Two different left rays on the same right ray with unequal range.
        dup, far, groups = s.collisions(np.array([8, 10, 8]), np.array([1, 1, 2]), np.array([3., 5., 3.]))
        self.assertEqual((dup.tolist(), far.tolist(), groups), ([True, True, False], [True, False, False], 1))

    def test_interpolation(self):
        g = np.zeros((2, r.H, r.W), dtype=np.uint8)
        g[1, 100, 1200] = 255
        a, good = r.canvas(g)
        point = np.array([1200.])
        val, ok = s.sample(g[1], None, point, np.array([100]))
        self.assertTrue(ok[0] and val[0] == 255)
        val, ok = s.sample(a[1], good[1], point-r.AX-r.DELTA, np.array([100]))
        self.assertTrue(ok[0])
        self.assertAlmostEqual(float(val[0]), .941**2+.059**2, places=7)
        # A real right tap can be valid, while the virtual interpolation uses padding.
        self.assertTrue(s.sample(g[1], None, np.array([.029]), np.array([100]))[1][0])
        self.assertFalse(s.sample(a[1], good[1], np.array([.97]), np.array([100]))[1][0])
        self.assertTrue(s.sample(a[1], good[1], np.array([1.]), np.array([100]))[1][0])
        # Invalidate an interior right tap: a footprint can fail while its centre is valid.
        good[1, 100, 1302] = False
        self.assertTrue(s.sample(a[1], good[1], np.array([1301.]), np.array([100]))[1][0])
        self.assertFalse(s.sample(a[1], good[1], np.array([1301.5]), np.array([100]))[1][0])

    def test_two_paths_and_shifted_matches(self):
        rng = np.random.default_rng(384)
        g = rng.integers(0, 256, (2, r.H, r.W), dtype=np.uint8)
        # Construct a real nonzero native disparity on an artificial textured plane.
        g[1, :, :-17] = g[0, :, 17:]
        a, valid = r.canvas(g)
        u, v, d = np.array([1300]), np.array([1000]), np.array([17.])
        ref, support, _ = s.queries(g, a, valid, u, v, d)
        self.assertTrue(support.all() and s.classify(ref)[1].all())
        self.assertFalse(s.classify(s.queries(g, a, valid, u, v, d+2)[0])[1].any())
        # Deliberate virtual support fault: only the sixth query should lose support.
        valid[1, 1000-r.Y0, 1300-r.AX-226] = False
        changed, mask, _ = s.queries(g, a, valid, u, v, d)
        np.testing.assert_array_equal(changed[:, :5], ref[:, :5])
        self.assertFalse(mask[0, 5])
        valid[1, 1000-r.Y0, 1300-r.AX-226] = True
        # Deliberate native right corruption is not a mutation of the precomputed canvas.
        g[1, :, :] = 0
        changed, _, _ = s.queries(g, a, valid, u, v, d)
        np.testing.assert_array_equal(changed[:, 5], ref[:, 5])
        self.assertTrue(np.isnan(changed[:, :5]).all())
        g[1, 1:, :-17] = g[0, :-1, 17:]
        vertical = s.classify(s.queries(g, a, valid, u, v, d)[0])
        self.assertTrue(vertical[3][0])
        # Sparse synthetic core tests the exact full-denominator accounting.
        z = np.full((r.NY, r.NX), s.SENTINEL, dtype=np.int16)
        z[0, :5] = [-209*16, 0, 17*16, r.MAX_D*16, 16*(r.MAX_D+1)]
        state, stats = s.assess(dict(gray8=g, images=a, valid=valid), z)
        self.assertEqual(stats["answered"], 4)
        self.assertEqual(stats["flags"]["original_nonpositive"], 2)
        self.assertEqual(stats["ledger"]["outside_search"], 1)
        self.assertTrue(np.isnan(state["D"][~state["sgbm"]]).all())

    def test_positive_periodic_and_fold_failures(self):
        # Self-generated pattern. d=0 is the intended correspondence but d=8 is
        # equally good under both queries. An occluder with that pattern also passes.
        row = np.resize(np.array([8, 226, 177, 151, 75, 0, 1, 210], dtype=np.uint8), r.W)
        g = np.broadcast_to(row, (2, r.H, r.W)).copy()
        a, ok = r.canvas(g)
        u = np.array([1300, 1300])
        v = np.array([1000, 1000])
        d = np.array([0., 8.])
        scores, support, _ = s.queries(g, a, ok, u, v, d)
        self.assertTrue(support.all())
        self.assertTrue(s.classify(scores)[1].all())
        np.testing.assert_allclose(scores[0], scores[1], atol=1e-10)
        self.assertGreater(scores[:, 5].min(), .98)
        g[1, 1::2] = 0
        a, ok = r.canvas(g)
        scores = s.queries(g, a, ok, u, v, d)[0]
        usable, passed, _, _ = s.classify(scores)
        self.assertTrue(passed[:, 0].all() and not usable[:, 1].any())
        # No answers: all units are still counted, and no texture check is attempted.
        raw = np.full((r.NY, r.NX), s.SENTINEL, dtype=np.int16)
        _, stats = s.assess(dict(gray8=g, images=a, valid=ok), raw)
        self.assertEqual(stats["ledger"]["invalid_code"], r.N)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
    unittest.main(verbosity=2)
