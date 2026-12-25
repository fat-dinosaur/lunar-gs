"""Offline probes. No real image paths, measurement data or withheld case files are opened."""
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

import contract as c
import delivery
import observables as obs
import predict_track as runner
import prediction_stage as stage
import sensor
from beam_shift import frame_offsets


@contextmanager
def scratch():
    with tempfile.TemporaryDirectory(dir=c.HERE) as tmp:
        yield Path(tmp)


def blank_result():
    mode = dict(n_heights=0, n_evaluated=0, status="no_overlap", refined=[], coarse=[])
    return dict(status="no_overlap", chosen=None, modes=dict(intensity=mode, balanced=mode),
                sparse=dict(status="insufficient_valid_pixels", height_m=None, row_bias_px=None,
                            diagnostics={}, comparison="unavailable", bias_px=None, support=0))


def blank_sensor(window, strip_digest):
    info, starts = {}, []
    for i, pid in enumerate(c.PIDS, 1):
        sample, line = float(window["s"+str(i)]), float(window["l"+str(i)])
        info[pid] = dict(sample=sample, line=line, inside=True, reason="ok")
        starts.append(round(line)-200)
    return dict(zero_height=info, line0=starts, actual_line0=starts, finite=[0, 0],
                strip_sha256=[strip_digest, strip_digest])


class Contracts(unittest.TestCase):
    def test_gate_only(self):
        # Schema constants, no case values. Never call stage() with a fabricated pass.
        gate = dict(summary="local/mock/summary.json", summary_sha256="a"*64,
                    prediction_sha256="b"*64)
        report = dict(schema=c.ARTIFICIAL, split="test", n=5, qualified=4, dangerous=0,
                      proceed=True, prediction_sha256="b"*64,
                      tables_sha256={x+".csv": "0"*64 for x in
                                     ("locations", "methods", "edges", "sectors", "bearings")})
        stage.passage(gate, report)
        for name, bad in [("schema", "wrong"), ("split", "dev"), ("n", 4), ("qualified", 3),
                          ("dangerous", 1), ("proceed", False), ("prediction_sha256", "0"*64),
                          ("tables_sha256", {})]:
            with self.assertRaises(ValueError):
                stage.passage(gate, {**report, name: bad})

    def test_no_asset_before_authorization(self):
        with scratch() as base:
            with patch.object(c, "ROOT", base), patch.object(stage.Path, "cwd", return_value=base), \
                    patch.object(stage, "inputs", side_effect=AssertionError("asset probe")):
                with self.assertRaises(FileNotFoundError):
                    stage.stage("0"*64)
                lock = base/stage.LOCK
                lock.parent.mkdir(parents=True)
                c.write(lock, b"{}")
                with self.assertRaisesRegex(ValueError, "changed"):
                    stage.stage("0"*64)

    def test_direct_image_reader_is_locked(self):
        with scratch() as base, patch.object(c, "ROOT", base):
            with self.assertRaisesRegex(ValueError, "staged images only"):
                sensor.images(None, "0"*64)
        with scratch() as base, patch.object(c, "ROOT", base/stage.JOB):
            with self.assertRaisesRegex(ValueError, "working directory"):
                sensor.images(None, "0"*64)

    def test_native_dn(self):
        dn = np.full((2, 5064), -32768, dtype="<i2")
        dn[0, 23:26] = [32767, 1, -32752]
        dn[1, 5022:5025] = [-32753, 100, 10]
        out = sensor.to_if(dn)
        self.assertEqual(int(np.isfinite(out).sum()), 3)
        self.assertEqual(out[0, 24], np.float32(sensor.SCALE))
        self.assertEqual(out[0, 25], np.float32(-32752*sensor.SCALE))
        self.assertEqual(out[1, 5023], np.float32(100*sensor.SCALE))
        with self.assertRaises(ValueError):
            sensor.to_if(dn[:, ::2])
        with self.assertRaises(ValueError):
            sensor.to_if(dn.astype(">i2"))

    def test_assignments_and_resume(self):
        for count in (1, 2, 3, 7, 219):
            all_ids = [k for w in range(count) for k in runner.assigned(w, count)]
            self.assertEqual(sorted(all_ids), list(range(219)))
        for w, n in ((-1, 3), (0, 0), (2, 2), (0, 220)):
            with self.assertRaises(ValueError):
                runner.assigned(w, n)
        with scratch() as base:
            path = base/"record"
            c.write(base/"record.part", b"pre")
            delivery.persist(path, b"prefix")
            delivery.persist(path, b"prefix")
            self.assertEqual(path.read_bytes(), b"prefix")
            with self.assertRaises(ValueError):
                delivery.persist(path, b"other")
            c.write(base/"other.part", b"bad")
            with self.assertRaises(ValueError):
                delivery.persist(base/"other", b"mismatch")

    def test_whitelist_and_no_network(self):
        for item in ("socket.connect", "socket.getaddrinfo", "urllib.Request"):
            with self.assertRaises(RuntimeError):
                runner.offline(item, ())
        self.assertEqual(len(stage.inputs(obs.BASE)), 29)
        self.assertFalse(any(x.endswith(("score.py", "development.py")) for x in stage.inventory()))
        with scratch() as path:
            (path/"unknown").touch()
            with self.assertRaises(ValueError):
                stage.scan(path, set(), complete=False)
            with patch.object(Path, "is_junction", return_value=True):
                with self.assertRaises(ValueError):
                    c.clean(path)

    def test_software_copy_only(self):
        # Isolate sources and the permitted local runtime, never copy observational assets.
        with scratch() as base:
            public = {}
            for name in stage.PINS["sha256_lf"]:
                source = obs.BASE/name
                public[name] = c.file_digest(source)
            orbit = {p: digest for p, digest in stage.inputs(obs.BASE).items()
                     if p.startswith(("local/orbit/", "local/lunokhod_orbit/"))}
            self.assertEqual(len(orbit), 17)
            stage.copy_assets(obs.BASE, base, {**public, **stage.PINS["spiceypy"], **orbit})
            for file in stage.CODE:
                name = "05_算法代码/double_right_image/"+file
                stage.copy_assets(c.ROOT, base, {name: c.file_digest(c.ROOT/name)})
            protocol = base/stage.PROTOCOL
            protocol.parent.mkdir(parents=True)
            c.write(protocol, b"source-inventory-probe")
            source = stage.source_list(base)
            self.assertEqual(set(source), set(stage.inventory()))
            code = """
import sys
sys.path[:0]=['05_算法代码/double_right_image','05_算法代码','local/pkg/Lib/site-packages']
from predict_track import offline
sys.addaudithook(offline)
from observables import positions
import double_right as model
from double_right import ROOT, PIDS
import sensor
from pathlib import Path
import spiceypy
assert ROOT == Path.cwd() and len(positions()) == 219
assert spiceypy.ktotal('ALL') == 0
assert spiceypy.__version__ == '8.4.0'
with model.rt.pair(shared=ROOT, solution="grail", timing="pds3", bus="v02") as cams:
    for site in positions():
        top = sensor.geometry(cams, model, site)["line0"]
        assert len(top) == 2
assert spiceypy.ktotal('ALL') == 0
"""
            env = dict(os.environ, PYTHONPATH="", PYTHONUTF8="1")
            subprocess.run([sys.executable, "-B", "-c", code], env=env, cwd=base, check=True)
            stage.scan(base, {*source, *stage.PINS["spiceypy"], *orbit}, complete=True)


class Pressure(unittest.TestCase):
    def test_reference_operator(self):
        site = obs.positions()[0]
        layout = obs.Layout(site["lon_E"], site["lat_N"])
        grid = layout.frames[0][2].grid
        e, s = grid.es()
        surface = np.stack([10.+j+.03*e+.04*j*s+.15*np.sin(e*.9+j) for j in range(6)])
        maps = dict(zip(c.METHODS, surface), common=obs.FULL, fixed=obs.FULL)
        public, table = obs.summarize(site, maps)
        self.assertTrue(table["full"].all())
        self.assertEqual(table["disc_m"].shape, (len(site["point_keys"]), 6, 17, 17))
        for keys, pairs, plan in layout.frames:
            for radius, sl in [("3", slice(4, 13)), ("6", slice(0, 17))]:
                ref = frame_offsets(grid, surface, obs.FULL, plan.p, 5., plan.ij, obs.AXIS[sl])
                for q, (a, b, *_) in enumerate(pairs):
                    i, j = [site["point_keys"].index(k) for k in (a, b)]
                    delta = table["disc_m"][j, :, sl, sl]-table["disc_m"][i, :, sl, sl]
                    np.testing.assert_allclose(delta, ref["pred_m"][q], rtol=0., atol=1.e-9)
                    for field in ("interpolation_m", "numerical_m"):
                        vals = [np.asarray(public["spots"][x]["pressure"][radius][field])
                                for x in (i, j)]
                        np.testing.assert_allclose(vals[0]+vals[1], ref[field][q], rtol=0., atol=1.e-12)

    def test_independent_domains(self):
        z = np.ones((6, 129, 129))
        p = np.zeros(2)
        mask = obs.FULL.copy()
        mask[64, 70] = False
        a, values, valid = obs.pressure(p, z, mask,
                                        dict(disc_full=True, disc_m=[1.]*6, clearance_m=7.5))
        self.assertTrue(a["3"]["circle_full"] and a["3"]["box_full"])
        self.assertFalse(a["6"]["circle_full"] or a["6"]["box_full"])
        self.assertTrue(np.isnan(values[:, ~valid]).all())
        self.assertEqual(a["3"]["nodes_full"], 81)
        mask = obs.FULL.copy()
        mask[70, 70] = False
        a, _, _ = obs.pressure(p, z, mask, dict(disc_full=True, disc_m=[1.]*6,
                                                 clearance_m=7.5*np.sqrt(2.)))
        self.assertTrue(a["6"]["circle_full"])
        self.assertFalse(a["6"]["box_full"])
        self.assertIsNone(a["6"]["numerical_m"])


class Issuance(unittest.TestCase):
    def test_all_blank_no_publication(self):
        # Only geometry and deliberately all-null delivery. No real job, stage, or image reader.
        with scratch() as out:
            sites = obs.positions()
            job = dict(schema="BLANK-SELFTEST-ONLY")
            digest = c.sha(c.encode(job))
            h = delivery.identify(np.full((400, 5064), np.nan, np.float32))
            path = obs.DATA/"lunokhod_orbit/station_windows.csv"
            with path.open(encoding="utf-8", newline="") as f:
                windows = list(csv.DictReader(f))
            for station, row in zip(sites, windows, strict=True):
                self.assertEqual(station["site"], row["site"])
                delivery.save_case(out/station["key"], c.binding(station, digest),
                                   blank_sensor(row, h), blank_result(), {})
            with self.assertRaises(ValueError):
                runner.issue(out, job, digest, sites[:-1])
            first = runner.issue(out, job, digest, sites)
            second = runner.issue(out, job, digest, sites)
            self.assertEqual(first, second)
            _, records = c.read_seal(out/"sealed", first)
            self.assertEqual(len(records), 219)
            self.assertEqual(sum(len(r["spots"]) for r in records), 1266)
            self.assertEqual(sum(len(r["same_edges"]) for r in records), 696)
            self.assertTrue(all(s["common"]["disc_m"] == 6*[None]
                                for r in records for s in r["spots"]))
            last = out/"219/pressure.npz"
            last.write_bytes(last.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError, "changed"):
                delivery.read_case(last.parent, c.binding(sites[-1], digest))
            sealed = out/"sealed/219.json"
            sealed.write_bytes(sealed.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError, "changed"):
                c.read_seal(out/"sealed", first)


if __name__ == "__main__":
    unittest.main()
