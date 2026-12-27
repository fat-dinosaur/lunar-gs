"""Run pinned project definitions with synthetic timing backend, trajectories and bytes only."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import NamedTuple
from unittest import TestCase, main

import numpy as np
from scipy.optimize import brentq

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from primary_reader import PIDS, SCENES, Window, check_camera, project_if
from primary_reader.spec import require
from primary_reader.test_reader import Fabricated
from primary_reader.verify import definition, snapshot, verify_records, verify_xml


def synthetic(pid):
    """Extract only code definitions after checking their hashes. No real SPICE calls."""
    s = SCENES[pid]
    cal = definition("repeat_geometry/runtime.py", "CAL")["CAL"]
    pool = dict(cal, FOCAL_LENGTH=701.57, OD_K=1.83e-5, BORESIGHT_SAMPLE=2496.,
                PIXEL_SAMPLES=5064, BORESIGHT_LINE=0, PIXEL_PITCH=.007,
                TRANSX=[0., 0., 0.], TRANSY=[0., -.007, 0.])

    def lookup(key, start, size):
        require(key.startswith("INS-85610_") and start == 0, "head")
        v = np.atleast_1d(pool[key.removeprefix("INS-85610_")])
        require(len(v) == size, "kernel key length")
        return v

    def clock(body, count):
        require(body == -85 and count == s.clock_pre, "preroll")
        return 200000000.  # arbitrary, not an ephemeris time for the site

    fake = SimpleNamespace(gdpool=lookup, namfrm={"LRO_LROCNACR":-85610}.__getitem__, scs2e=clock)
    raw_type = definition("orbit/pushbroom.py", "Ray", "NAC", dataclass=dataclass,
                          np=np, math=math, sp=fake, SCENES={pid:snapshot(s)}, brentq=brentq)["NAC"]
    raw = raw_type(pid)
    radius, altitude, origin = 1737400., 70000., 26112.

    # Controlled synthetic translations only. No orbit files or real attitude.
    def pose(line):
        return np.array([line-origin, 0., radius+altitude]), np.diag([1.,-1.,-1.])
    raw.pose = pose

    def world(east, north, height=0.):
        return np.stack(np.broadcast_arrays(north, east, radius+np.asarray(height)), axis=-1)

    locate = definition("repeat_geometry/runtime.py", "locate", np=np, R=radius, require=require)["locate"]
    geo = SimpleNamespace(require=require, world=world, coordinates=lambda site,e,n:(e,n),
                          SOURCE={"sites":{"primary":{"latitude":0.}}}, locate=locate)
    knots = np.array([-.5, 52223.5])
    batch_type = definition("repeat_projection/forward.py", "_BLOCK", "_GUARD", "Projection",
                            "_dot", "Camera", NamedTuple=NamedTuple, np=np, geo=geo,
                            _nodes=lambda *_:(knots, np.empty(0)))["Camera"]
    batch = batch_type("primary", None, raw)
    rays = definition("repeat_projection/rays.py", "_BLOCK", "RayBatch", "_broadcast", "_rows",
                      "rays", NamedTuple=NamedTuple, np=np)["rays"]
    return raw, batch, rays, world


class GeometryTests(TestCase):
    def test_registered_pair_and_reject_modified_xml(self):
        images, labels = verify_records()
        for pid in PIDS:
            with self.assertRaisesRegex(ValueError, "XML identity"):
                verify_xml(pid, b"x"*SCENES[pid].xml_bytes, images, labels)

    def test_clocks_without_pose_data(self):
        for pid, ms, expected_drift in zip(PIDS, [.371733,.380267], [-.04774749,.04667602]):
            raw, batch, _, _ = synthetic(pid)
            self.assertEqual(check_camera(raw,pid), "raw")
            self.assertEqual(check_camera(batch,pid), "batch-with-raw")
            s = SCENES[pid]
            for line in [-.5, 0., 100.25, 52223.5]:
                self.assertAlmostEqual(raw.et(line)-raw.preroll,
                                       (1024.5+line)*s.period, delta=6.e-8)
            self.assertAlmostEqual((ms/float(s.exposure_ms)-1)*53248, expected_drift, places=7)
            raw.period = ms*1.e-3*1.0045
            with self.assertRaisesRegex(ValueError, "clock"):
                check_camera(batch,pid)

    def test_two_way_projection_and_tile_offsets(self):
        for pid in PIDS:
            raw, batch, rays, world = synthetic(pid)
            win = Window(26102,26123,2480,2510)
            b = Fabricated(pid).read(win)
            east = np.array([-5.,0.,3.4])
            north = np.array([-4.5,0.,1.25])
            p = world(east,north)
            proj, out = project_if(b,batch,east,north,min_margin=64)
            self.assertTrue(np.all(proj.valid & out.valid))
            np.testing.assert_allclose(proj.line,26112+north,atol=1e-9,rtol=0)
            self.assertTrue(proj.sample[0] < 2495 == proj.sample[1] < proj.sample[2])
            np.testing.assert_allclose([raw.project(pt) for pt in p],
                                       np.stack((proj.sample,proj.line),axis=1),atol=1e-8,rtol=0)
            self.assertEqual(win.native(10,15), (2495,26112))
            np.testing.assert_allclose(out.signal, (17*proj.line+3*proj.sample-14*32000)/32767.,
                                       rtol=0, atol=1.e-14)
            a = rays(batch,proj.sample,proj.line)
            self.assertTrue(a.valid.all())
            expected = p-a.origin
            expected /= np.linalg.norm(expected,axis=1,keepdims=True)
            np.testing.assert_allclose(a.direction, expected, atol=1e-14, rtol=0)
            for i in range(3):
                ray = raw.ray(proj.sample[i],proj.line[i])
                np.testing.assert_allclose(ray.direction, a.direction[i], atol=1e-14, rtol=0)
            batch._exact = None
            self.assertEqual(check_camera(batch,pid), "batch-detached")
            _, q = project_if(b,batch,east,north)
            np.testing.assert_allclose(q.signal,out.signal,atol=1e-14,rtol=0)

    def test_half_open_camera_and_invalid_batch_mask(self):
        raw, batch, rays, _ = synthetic(PIDS[0])
        u = [23.499,23.5,5023.499,5023.5,25,25]
        v = [0,0,0,0,-.5,52223.5]
        expected = [False,True,True,False,True,False]
        self.assertEqual([raw.inside(x,y) for x,y in zip(u,v)],expected)
        np.testing.assert_array_equal(rays(batch,u,v).valid,expected)
        b = Fabricated().read(Window(26111,26114,2494,2497))
        hit, vals = project_if(b,batch,[0.,0.,0.,251.],[0.,1.,2.,0.])
        np.testing.assert_array_equal(hit.valid,[True,True,True,False])
        np.testing.assert_array_equal(vals.valid,[True,True,False,False])
        hit, vals = project_if(b,batch,0.,0.,min_margin=2600.)
        self.assertTrue(np.isfinite(hit.sample))
        self.assertFalse(hit.valid or vals.valid)
        self.assertTrue(np.isnan(vals.signal))

    def test_wrong_camera_rejected(self):
        raw, batch, _, _ = synthetic(PIDS[0])
        with self.assertRaises(ValueError):
            check_camera(batch,PIDS[1])
        for obj,attr,bad in [(batch,"pitch",.007), (batch,"bore",2495.), (batch,"site","other"),
                             (raw,"frame","wrong"), (raw,"ns",5000), (raw,"span",(25,5021))]:
            orig = getattr(obj,attr)
            setattr(obj,attr,bad)
            with self.assertRaises(ValueError):
                check_camera(batch,PIDS[0])
            setattr(obj,attr,orig)


if __name__ == "__main__":
    main()
