"""Real engine API on an invented analytical world. No SPICE, release, camera file or case IO."""
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ["GIT_NO_LAZY_FETCH"] = "1"
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aperture_blind import predict, score, seal, seals as s
from aperture_blind.test_synthetic import stations, geo, markers
import numpy as np


BASE_SOURCES = s.base.sources


def public_code_only():
    """Exercise E020 inventory code while replacing all station and camera tables by markers."""
    marker = b"no station or camera data\n"
    digest = s.sha(marker)
    plan = dict(development_site=s.base.DEV_WINDOW, camera=s.base.PIDS, held_count=5,
                stations=dict(latitude_edges_deg=s.base.BANDS, height_interval_m=[-4300, 3450],
                              inset_px=64, sha256=digest))
    original = Path.read_bytes

    def code_or_marker(path):
        if path == s.DATA/"eimmart_sim/plan.json":
            return s.encode(plan)
        if path.suffix in {".py", ".md"} or path.name in {"sources.json", "camera_sources.json",
                                                          "E020.json"}:
            return original(path)
        return marker

    with patch.object(Path, "read_bytes", code_or_marker), \
         patch.multiple(s.base, INPUTS_SHA_LF=digest, WINDOWS_SHA=digest):
        return BASE_SOURCES()


def at_origin():
    # Retain the token for dev routing only. Move the entire artificial grid to 0°, 0°.
    centers, points, links = stations("dev")
    k, = centers
    lon0, lat0, n = centers[k]
    centers[k] = (0., 0., n)
    for pid, (seq, channel, lon, lat, clock) in points[k].items():
        points[k][pid] = (seq, channel, (lon-lon0)*np.cos(np.deg2rad(lat0)), lat-lat0, clock)
    return centers, points, links


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    def test_analytic(self):
        self.check_speed(-1.25)

    def test_high_row_scale(self):
        self.check_speed(-.60)

    def check_speed(self, speed):
        self.assertNotIn("spiceypy", sys.modules)
        self.enterContext(patch.object(sys, "path", [str(s.DATA), str(s.ALG), *sys.path]))
        import eimmart_pair as old
        import aperture_pair as new
        from eimmart_pair.test_target import artificial
        from eimmart_pair.synthetic import BIAS, HEIGHT, strips

        self.assertIs(old.rt, new.rt)
        self.assertIs(old.Strip, new.Strip)
        self.assertIsNot(old.core, new.core)
        for m in (old, new):
            self.assertEqual((m.METHODS, m.N, m.SPACING, m.PIDS),
                             (s.base.METHODS, geo.N, geo.GSD, s.base.PIDS))
        self.assertIs(old.core.cropped, old.core.volume.__globals__["cropped"])
        self.assertIsNot(new.core.cropped, new.core.volume.__globals__["cropped"])
        self.assertIs(new.core.cropped, new.core.refine.__globals__["cropped"])
        self.assertEqual(len(new.bindings.verify()["sha256_lf"]), 30)

        def cameras():
            cams = artificial()
            for camera in cams.values():
                camera.speed = speed
            return cams

        @contextmanager
        def fake_pair():
            cams = cameras()
            try:
                yield cams
            finally:
                cams.clear()
                cams.model.SCENES.clear()
                cams.model.sp.ktotal = lambda role: 0

        self.enterContext(patch.object(old.rt, "pair", fake_pair))
        self.enterContext(patch.object(predict, "bind_model", side_effect={"old": old, "new": new}.__getitem__))
        self.enterContext(patch.object(s.base, "sources", side_effect=public_code_only))
        if not (s.PROJECT/"06_实验与结果/protocols/E022.json").exists():
            # c216e5e only delivers engine sources. In that development merge, use exactly
            # the two public protocol blobs from the controller's named registration.
            keys = ["06_实验与结果/protocols/E022"+ext for ext in (".json", "_实施.md")]
            registered = {k: subprocess.check_output(["git", "show", "e2068af:"+k],
                                                      cwd=s.PROJECT) for k in keys}
            self.enterContext(patch.object(s, "protocol_files", return_value=registered))
        self.enterContext(patch.object(s.base, "windows", return_value={s.base.DEV_WINDOW: markers.BOUNDS}))
        self.enterContext(patch.object(geo, "catalog", return_value=at_origin()))
        root = Path(self.enterContext(TemporaryDirectory(dir=s.HERE)))
        img, labels, pkg, out, pin = (root/v for v in ("img", "labels", "pkg", "out", "pin.txt"))
        img.mkdir()
        native = strips(cameras())
        data = np.stack([layer.data for layer in native])
        data[:, :, :24] = data[:, :, 5024:] = np.nan
        np.savez(img/"image.npz", if_image=data, pid=np.array(old.PIDS),
                 line0=np.array([x.top for x in native], np.int32), lon_E=0., lat_N=0.)
        del data, native
        for arm in s.ARMS:
            predict.predict("dev", arm, img, pkg/arm)
        pin.write_bytes(seal.seal("dev", pkg).encode())
        _, checked = s.verify(pkg, "dev", pin)
        results = []
        for arm in s.ARMS:
            receipt, maps, _ = checked[arm].cases["dev", "1"]
            result = receipt["result"]
            self.assertEqual(result["status"], "ok")
            self.assertAlmostEqual(result["chosen"]["height_m"], HEIGHT, delta=.5)
            self.assertAlmostEqual(result["chosen"]["bias_px"], BIAS, delta=.2)
            self.assertEqual(set(maps), s.base.MAPS)
            print(arm, result["chosen"], result["sparse"]["status"],
                  int(maps["common6"].sum()), int(maps["common"].sum()), flush=True)
            results.append(result)
        for field in ("chosen", "status", "modes", "sparse"):
            self.assertEqual(s.encode(results[0][field]), s.encode(results[1][field]))
        del checked
        labels.mkdir()
        # Radial height field of the manufactured plane x=R+HEIGHT in a local radial grid.
        v, u = (np.indices((geo.N, geo.N))-geo.MID)*geo.GSD
        z = (1737400.+HEIGHT)*np.sqrt(1.+(u*u+v*v)/1737400.**2)-1737400.
        np.savez(labels/"truth.npz", height_m=z, spacing_m=geo.GSD,
                 lon_E=0., lat_N=0., row_bias_px=BIAS)
        digest = score.score("dev", pkg, pin, labels, out)
        summary = s.base.checked_json(out/"summary.json", digest)
        self.assertIsNone(summary["proceed"])
        self.assertIsNone(summary["extension_pass"])
        row, = csv.DictReader((out/"pairs.csv").read_text(encoding="utf-8").splitlines())
        print("speed", speed, "gain/loss", [(k, row[k+"_gained"], row[k+"_lost"])
                                          for k in ("common6", "common")], flush=True)
        self.assertNotIn("spiceypy", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
