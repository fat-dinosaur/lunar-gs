"""Offline checks. No images or measured elevations. Run as a script from the worktree."""
import csv
import io
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info

import runtime as rt
from audit import MODES, direct_checks
from gate import locked
from inputs import inventory
from reiner_orbit.audit import MID, Rig, records
from reiner_orbit.support import windows
from reference import CACHE, HERE, FRAME, PIDS, R, PLAN
from sites import GUARDS, LEVELS, endpoints
from support import Window, read_windows, supported_nodes, node_runs
from transfer import CDR, TOTAL, request


class Right(Rig):
    optical = dict(Rig.optical, FOCAL_LENGTH=[701.57], BORESIGHT_SAMPLE=[2496.],
                   OD_K=[1.83e-5], TRANSY=[0., -.007, 0.])

    @staticmethod
    def namfrm(frame):
        if frame != "LRO_LROCNACR":
            raise ValueError("wrong frame")
        return -85610

    def gdpool(self, name, first, count):
        if not name.startswith("INS-85610_"):
            raise ValueError("wrong ID")
        return super().gdpool(name.replace("85610", "85600"), first, count)

    def pxform(self, source, dest, et):
        self.namfrm(source)
        return super().pxform("LRO_LROCNACL", dest, et)


def mock_cameras():
    records_by_id = {}
    for r in records():
        pid = r["PRODUCT_ID"][:-2]+"RC"
        records_by_id[pid] = dict(r, FRAME_ID="RIGHT", PRODUCT_ID=pid)
    rig = Right()
    cams = rt.construct(rig, records_by_id)
    rt.validate_clock(cams, rig, records_by_id)
    return cams


class Artificial(unittest.TestCase):
    def test_axes(self):
        p = rt.world(0., 0.)
        e, s, u = rt.esu(p).T
        np.testing.assert_allclose([e, s, u], [[0, 1, 0], [0, 0, -1], [1, 0, 0]])
        g = rt.Grid(0., 0.)
        np.testing.assert_allclose(g.exact(77., -87., 12.), g.axes@np.array(g.radial(77., -87.))*(R+12),
                                   rtol=0, atol=1.e-8)
        np.testing.assert_allclose(np.linalg.norm(endpoints(p), axis=1), R, rtol=0, atol=1.e-8)
        with self.assertRaises(ValueError):
            rt.world(0, 91)

    def test_right_and_triangulation(self):
        cams = mock_cameras()
        points = [rt.world(0, 0), rt.world(.02, .04, 250)]
        for p in points:
            rays = []
            for c in cams.values():
                self.assertEqual(c.id, -85610)
                self.assertEqual(c.pitch, -.007)
                np.testing.assert_allclose(c.project(points[0]), (2495., MID), atol=1e-6, rtol=0)
                self.assertTrue(c.inside(23.5, -.5))
                self.assertFalse(c.inside(5023.5, MID))
                self.assertFalse(c.inside(24, 52223.5))
                self.assertLess(c.project(rt.world(.001, 0))[0], 2495.)
                with self.assertRaises(ValueError):
                    c.ray(0, MID)
                rays.append(c.ray(*c.project(p)))
            q, gap, _ = cams.model.triangulate(*rays)
            self.assertLess(gap, .003)
            self.assertLess(math.dist(q, p), .003)

    def test_mask_and_bad_inputs(self):
        cam = next(iter(mock_cameras().values()))
        g = rt.Grid(0., 0.)
        v = rt.Lines(g, cam, half=10)
        xyz = g.radial(np.array([0., 0., 2000.]), np.array([0., 100., 0.]))
        u, l = v.project(xyz, 0.)
        self.assertEqual(np.isfinite(u+l).tolist(), [True, False, False])
        self.assertTrue(np.isfinite(v.project(xyz, 0., diagnostics=True)[0][2]))
        with self.assertRaises(ValueError):
            rt.construct(Right(), {row["PRODUCT_ID"]: row for row in records()})
        with self.assertRaises(ValueError):
            rt.project({}, 0, 0)
        with self.assertRaises(ValueError):
            with rt.pair(shared="not-a-source"):
                pass

    def test_public_reader(self):
        w = Window("test", 0, 0., 0., (), False, "1"*89, "0"*89, "checked")
        self.assertEqual(supported_nodes(w), ())
        self.assertEqual(node_runs(w, box=False), ((-11000, 11000),))
        missing = Window("test", 0, 0., 0., (), False, "0"*89, "", "no_center_root")
        with self.assertRaises(ValueError):
            supported_nodes(missing)
        with self.assertRaises(ValueError):
            read_windows(io.StringIO("site,orbit\n"))

    def test_refinement_and_unseen_gap(self):
        a = windows([-1, 0, 1, 2, 3], lambda z: z < -.5 or z > 1.6)
        self.assertTrue(-.6 < a[0][1] < -.5 and 1.6 < a[1][0] < 1.7)
        self.assertEqual(windows([0, 1], lambda z: not .4 < z < .6), [[0, 1]])


class Metadata(unittest.TestCase):
    def test_locked_identity_and_budget(self):
        stations, cams = locked()
        self.assertEqual(tuple(r["pid"] for r in cams), PIDS)
        self.assertEqual((len(stations), len(set(r["orbit"] for r in stations))), (436, 16))
        self.assertEqual(stations[0]["site"], "876-19-1")
        for name, text in inventory().items():
            self.assertEqual((HERE/name).read_text(encoding="utf8"), text)
        self.assertTrue(all((CACHE/(p+".lbl")).stat().st_size == 5064 for p in PIDS))

    def test_forbidden_ranges_reject_before_http(self):
        with patch("transfer.log", side_effect=AssertionError("journal must stay closed")):
            for start, size in ((0, 5065), (5064, 1), (2048, 3017), (None, 2048)):
                with self.assertRaises(ValueError):
                    request(None, CDR+PIDS[0]+".IMG", size, start, TOTAL)

    def test_kernel_chain_and_import(self):
        from next_orbit import runtime as api
        self.assertEqual((api.PIDS, api.FRAME, api.R), (PIDS, FRAME, R))
        first = locked()[0][0]
        xy = tuple(float(first[k]) for k in ("lon_e_deg", "lat_n_deg"))
        with api.pair() as cams:
            checks = direct_checks(cams)
            self.assertLess(checks["max_direct_sphere_m"], .0001)
            self.assertLess(checks["max_roundtrip_px"], .002)
            self.assertIsNone(checks["max_sincpt_m"])
            self.assertEqual(len(api.envelope(cams, *xy, [-11000, 0, 11000])), 3)
            views = api.build(None, cams, *xy)
            for v in views:
                p = api.project(cams, *xy)[v.cam.pid]
                self.assertEqual((p["sample"], p["line"]), v.center)
            with self.assertRaises(ValueError):
                api.envelope(cams, *xy, [np.nan])
        self.assertFalse(cams)

    def test_reports(self):
        self.assertEqual(list(read_windows()), [r["site"] for r in locked()[0]])
        audit = json.loads((HERE/"geometry.json").read_text(encoding="utf8"))
        self.assertEqual(set(audit["modes"]), {"_".join(m) for m in MODES})
        with (HERE/"station_windows.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for row, locked_row in zip(rows, locked()[0], strict=True):
            self.assertEqual({k: row[k] for k in locked_row}, locked_row)
            for m in GUARDS:
                for mode in ("center", "box"):
                    field = f"{mode}_mask_{m}"
                    bits = row[field]
                    if not bits:
                        self.assertTrue(mode == "box" and row["interpolated"] != "checked")
                        continue
                    self.assertEqual(len(bits), len(LEVELS))
                    self.assertEqual(bits.count("1"), int(row[f"{mode}_n_{m}"]))
                    self.assertEqual(bits[LEVELS.index(0)], row[f"{mode}_zero_{m}"])
                    for other in (row[f"center_mask_{m}"], row[f"{mode}_mask_0"]):
                        self.assertTrue(all(a <= b for a, b in zip(bits, other, strict=True)))
            if row["zero_visible"] == "1":
                self.assertLessEqual(float(row["closure_m"]), PLAN["checks"]["max_synthetic_closure_m"])


if __name__ == "__main__":
    if any(t["num_threads"] != 1 for t in threadpool_info()):
        raise RuntimeError("single-threaded CPU only")
    unittest.main(verbosity=2)
