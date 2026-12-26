"""Test public camera definitions with manufactured timing and poses, offline."""
import ast
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jackson_pair.bindings import DATA, FRAME, METHODS, PIDS, R, ROOT
from jackson_pair.solver import Solver
from jackson_pair.synthetic import Cameras, strips
from jackson_pair.target import LOCK, MAIN, check_api


def snapshot():
    """Code-only. Do not import a live runtime or read its cache or tables."""
    raw = {}
    for path, expected in LOCK["sha256_lf"].items():
        data = subprocess.check_output(["git", "show", LOCK["commit"]+":"+path], cwd=ROOT)
        if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise AssertionError("bad camera snapshot")
        raw[path] = data
    # Same public E008 definitions blob selected by next_orbit.reference.
    raw[DATA+"lunokhod_orbit/runtime.py"] = subprocess.check_output(
        ["git", "cat-file", "blob", "f5d2877c815f0711161fd0e1401ee853951f13ef"], cwd=ROOT)
    return raw


def api(raw):
    def select(path, names, **bindings):
        tree = ast.parse(raw[DATA+path], filename=path)
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in names]
        ns = dict(np=np, R=R, PIDS=PIDS, contextmanager=contextmanager, **bindings)
        exec(compile(tree, path, "exec", dont_inherit=True), ns)
        return {k: ns[k] for k in names}

    check = select("next_orbit/reference.py", ("check",))
    axes = select("reiner_orbit/runtime.py", ("world", "esu"), **check)
    right = select("lunokhod_orbit/runtime.py", ("build",), **check, **axes)
    # Reference the real signature only. No call to pair or opening of kernels.
    entry = select("next_orbit/runtime.py", ("pair", "build"), api=SimpleNamespace(**right))
    return SimpleNamespace(PIDS=PIDS, R=R, FRAME=FRAME, **axes, **entry)


def artificial(engine="direct"):
    cams = Cameras()
    cams.engine = engine
    cams.solution, cams.timing, cams.bus = "grail", "pds3", "v02"
    files = {"-85": "lro_es_04_grgm900c_l600.bsp",
             "-85000": "lrosc_2013011_2013021_v02.bc",
             "-85610": "lrolc_2012366_2013032_v09.bc"}
    cams.coverage = {pid: {k: dict(file=f, margin_s=.5) for k, f in files.items()} for pid in PIDS}
    scenes, scans = {}, []
    for i, pid in enumerate(PIDS):
        c = cams[pid]
        c.frame = "LRO_LROCNACR"
        c.period = .9008*.001*1.0045
        c.et = lambda line, start=i*100., p=c.period: start+(line+.5)*p
        scans.append((c.et(-.5)-1.e-6, c.et(c.nl-.5)+1.e-6, {int(k): None for k in files}))
        scenes[pid] = dict(PRODUCT_ID=pid, FRAME_ID="RIGHT", PRODUCT_TYPE="CDR")
    sp = (SimpleNamespace(scan=scans, coverage=cams.coverage) if engine == "direct"
          else SimpleNamespace(ktotal=lambda kind: 12))
    cams.model = SimpleNamespace(sp=sp, SCENES=scenes)
    return cams


class Target(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = api(snapshot())

    def test_runtime(self):
        check_api(self.rt)
        for engine in ("direct", "cspice"):
            MAIN.check(artificial(engine))

    def test_reject_wrong_context(self):
        for key, value in (("engine", "other"), ("timing", "xml"), ("solution", "regular"),
                           ("bus", "v01")):
            bad = artificial()
            setattr(bad, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                MAIN.check(bad)
        for wrong in ("closed", "file", "period", "gap", "object", "margin", "optics",
                      "scene", "timing", "cleared", "pool"):
            bad = artificial("cspice" if wrong == "pool" else "direct")
            c, sp = bad[PIDS[0]], bad.model.sp
            if wrong == "closed":
                bad.clear()
            elif wrong == "file":
                bad.coverage[PIDS[0]]["-85000"]["file"] = "lrosc_2013021_2013032_v02.bc"
            elif wrong == "period":
                c.period = .0008534232
            elif wrong == "gap":
                sp.scan[0] = (0., c.et(c.nl-1), sp.scan[0][2])
            elif wrong == "object":
                del sp.scan[1][2][-85610]
            elif wrong == "margin":
                del bad.coverage[PIDS[0]]["-85"]["margin_s"]
            elif wrong == "optics":
                c.bore += 1.
            elif wrong == "scene":
                bad.model.SCENES[PIDS[1]]["FRAME_ID"] = "LEFT"
            elif wrong == "timing":
                sp.scan.reverse()
            elif wrong == "cleared":
                sp.scan.clear()
            else:
                bad.model.sp = SimpleNamespace(ktotal=lambda kind: 13)
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                MAIN.check(bad)

    def test_runtime_geometry_and_solve(self):
        s = Solver(self.rt, MAIN)
        cams = artificial()
        native = strips(cams)
        views = s.build_views(cams, 0., 0., native)
        for item in s.diagnostics.check_projection(views):
            self.assertEqual((item["same_domain"], item["n"]), (27, 27))
            self.assertLess(item["maximum"], 1.e-7)
        for view in views:
            outside = view.project(view.grid.radial(8000., 0.), 0.)
            self.assertTrue(np.isnan(outside).all())
        result, maps = s.solve_pair(cams, 0., 0., native)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["chosen"]["height_m"], 48., delta=.5)
        self.assertAlmostEqual(result["chosen"]["bias_px"], 6., delta=.2)
        self.assertEqual(result["counts"]["common"], int(maps["common"].sum()))
        self.assertTrue(0 < maps["common"].sum() <= maps["common6"].sum())
        for name in METHODS:
            self.assertTrue(np.isfinite(maps[name][maps["common"]]).all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
