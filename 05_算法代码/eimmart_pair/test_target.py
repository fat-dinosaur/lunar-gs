"""Real public build and solver APIs on artificial cameras. Never call rt.pair()."""
import ast
from contextlib import contextmanager
import csv
from functools import lru_cache
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import psutil

import eimmart_pair as model
from . import diagnostics
from .synthetic import BIAS, HEIGHT, cameras, old, strips
from .target import MAIN, check_api


def artificial():
    cams = cameras()
    cams.engine, cams.solution, cams.timing, cams.bus, cams.head = (
        "cspice", "grail", "pds3", "v02", "v07")
    cams.model.sp = SimpleNamespace(ktotal=lambda kind: 12)
    cams.model.SCENES = {}
    for pid, orbit in zip(model.PIDS, ("14225", "14227"), strict=True):
        c = cams[pid]
        c.frame, c.period = "LRO_LROCNACR", .0004248361985
        cams.model.SCENES[pid] = dict(PRODUCT_ID=pid, FRAME_ID="RIGHT", PRODUCT_TYPE="CDR",
                                      ORBIT_NUMBER=orbit, LINE_EXPOSURE_DURATION="0.422933 <ms>")
        cams.coverage[pid] = {
            "-85": dict(file="lro_sm_25_grgm900c_l600.bsp", margin_s=.1),
            "-85000": dict(file="e020_v02.bc", margin_s=0.),
            "-85610": dict(file="lrolc_2012213_2012245_v07.bc", margin_s=.2)}
    return cams


class Resource:
    """In-memory substitute for the 19-row manifest and its files."""
    def __init__(self, name="", parent=None):
        self.parent, self.name = parent, name

    def __truediv__(self, name):
        return Resource(name, self)

    def open(self, encoding):
        if self.name != "inputs.csv":
            raise AssertionError("unexpected request")
        choices = ["both"]*13+["grail", "regular", "v07", "v06", "v02", "v01"]
        rows = ["solution,kind,file,bytes,sha256"]
        for i, key in enumerate(choices):
            file = f"e020_{key}.bc" if key in ("v01", "v02") else f"item{i}"
            kind = "label" if i < 4 else "kernel"
            rows.append(f"{key},{kind},{file},1,fake")
        return StringIO("\n".join(rows))

    def resolve(self):
        return self

    def stat(self):
        return SimpleNamespace(st_size=1)


def context_fixture():
    """Only load and pair in a private namespace. All I/O terminals are fakes."""
    rt = model.rt
    tree = ast.parse(Path(rt.__file__).read_bytes())
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                 and f.name in ("load", "pair")]
    if [f.name for f in tree.body] != ["load", "pair"] or (
            ast.unparse(tree.body[1].body[0]) != "import spiceypy as sp"):
        raise AssertionError("unknown camera source")
    tree.body[1].body[0] = ast.parse("sp = pool").body[0]
    physical = artificial()
    selected, loaded = [], []
    timing = {"MULTIPLI_LINE_ERROR": .0045, "ADDITIVE_LINE_ERROR": 0.,
              "ADDITIONAL_PREROLL": 1024., "CONSTANT_TIME_OFFSET": 0.}
    pool = SimpleNamespace(ktotal=lambda kind: len(loaded), kclear=loaded.clear,
                           furnsh=loaded.append, gdpool=lambda key, *_: [timing[key[10:]]])

    def construct(sp, scenes):
        physical.model = SimpleNamespace(sp=sp, SCENES=scenes)
        return physical

    api = SimpleNamespace(parsed=lambda pid, _: physical.model.SCENES[pid].copy(),
                          coverage=lambda sp, cams: physical.coverage)
    env = dict(csv=csv, check=rt.check, HERE=Resource(), CACHE=Resource(), pool=pool,
               digest=lambda f: selected.append(f.name) or "fake", contextmanager=contextmanager,
               os=SimpleNamespace(path=SimpleNamespace(relpath=lambda f: f.name)), api=api,
               PIDS=model.PIDS, locked=lambda: None, lru_cache=lru_cache, construct=construct,
               validate_clock=lambda *args: None)
    exec(compile(tree, "<E020 artificial context>", "exec"), env)
    return env["pair"], selected, loaded


class Target(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "spiceypy" in sys.modules:
            raise RuntimeError("use a clean interpreter without loaded kernels")
        check_api(model.rt)

    def test_main_contract(self):
        MAIN.check(artificial())
        for key, value in (("solution", "regular"), ("timing", "xml"), ("bus", "v01"),
                           ("head", "v06"), ("engine", "direct")):
            cams = artificial()
            setattr(cams, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                MAIN.check(cams)
        for wrong in ("period", "file", "coverage", "pool", "label", "orbit", "optics", "closed"):
            cams = artificial()
            p = model.PIDS[1]
            if wrong == "period":
                cams[p].period = .00042293333333333333*1.0045
            elif wrong == "file":
                cams.coverage[p]["-85000"]["file"] = "e020_v01.bc"
            elif wrong == "coverage":
                del cams.coverage[p]["-85610"]["margin_s"]
            elif wrong == "pool":
                cams.model.sp.ktotal = lambda _: 0
            elif wrong == "label":
                cams.model.SCENES[p]["FRAME_ID"] = "LEFT"
            elif wrong == "orbit":
                cams.model.SCENES[p]["ORBIT_NUMBER"] = "14225"
            elif wrong == "optics":
                cams[p].bore += 1.
            else:
                cams.clear()
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                MAIN.check(cams)

    def test_runtime_context_on_fakes(self):
        for fail in (False, True):
            pair, selected, loaded = context_fixture()
            self.assertEqual(loaded, [])
            try:
                with pair() as cams:
                    MAIN.check(cams)
                    self.assertEqual(selected, [f"item{i}" for i in range(14)]+["item15", "e020_v02.bc"])
                    self.assertEqual(loaded, selected[4:])
                    if fail:
                        raise ArithmeticError("simulated interruption")
            except ArithmeticError:
                if not fail:
                    raise
            self.assertEqual((len(cams), len(loaded)), (0, 0))
        self.assertNotIn("spiceypy", sys.modules)

    def test_live_entry_on_fake_geometry(self):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cams = artificial()
        native = strips(cams)
        args = cams, 0., 0., native
        views = model.build_views(*args)
        for c in diagnostics.check_projection(views):
            self.assertEqual((c["same_domain"], c["n"]), (27, 27))
            self.assertLess(c["maximum"], 1.e-7)
        result, maps = model.solve_pair(*args)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["chosen"]["height_m"], HEIGHT, delta=.5)
        self.assertAlmostEqual(result["chosen"]["bias_px"], BIAS, delta=.2)
        self.assertGreater(maps["common"].sum(), 0)
        for six, names in ((False, model.METHODS), (True, model.SIX)):
            motion = diagnostics.motion_errors(views, maps, six_only=six)
            self.assertEqual(tuple(motion), names[1:])
        annotated = model.independent_route(*args, result, bounds=[])
        self.assertEqual(annotated["sparse"]["status"], "empty_bounds")
        self.assertNotIn("sparse", result)
        # Use the same public world/esu implementation to isolate the change
        # of solver binding from floating-point differences between camera APIs.
        orbit = SimpleNamespace(PIDS=old.Runtime.PIDS, R=model.rt.R, FRAME=model.rt.FRAME,
                                esu=model.rt.esu, world=model.rt.world, build=old.Runtime.build)
        ref = old.Solver(orbit, old.SYNTHETIC)
        r, m = ref.solve_pair(cameras(reference=True), 0., 0., native)
        self.assertEqual(result, r)
        self.assertEqual(maps.keys(), m.keys())
        for k, v in maps.items():
            self.assertEqual((v.dtype, v.shape), (m[k].dtype, m[k].shape))
            self.assertTrue(v.tobytes() == m[k].tobytes(), k)
        self.assertNotIn("spiceypy", sys.modules)
        peak = psutil.Process().memory_info().peak_wset
        self.assertLessEqual(peak, 800_000_000)
        print("arrays", len(maps), "peak bytes", peak, "choice", result["chosen"])


if __name__ == "__main__":
    sys.path.insert(0, str(model.ROOT/"04_月球数据"))
    unittest.main(verbosity=2)
