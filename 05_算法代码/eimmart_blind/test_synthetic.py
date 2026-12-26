"""Only generated markers, simple arrays, fake geometry and camera doubles."""
from contextlib import contextmanager
import csv
from inspect import signature
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import predict, nominal as geo, seals as s, score
    from .gate import decision, gate
else:
    import predict
    import nominal as geo
    import seals as s
    import score
    from gate import decision, gate

import numpy as np

N, M = geo.N, geo.MID
TOTAL = N*N
LAT = (23.61, 23.85, 24.1, 24.3, 24.56)
BOUNDS = [[-5000., 4250.]]
SOURCE_INVENTORY = s.sources


def layout_data(orbit=1, tracks=1):
    key = f"{orbit}-7-2"
    lon = 4.+orbit
    lat = LAT[orbit-1]
    windows = [dict(window=key, first_seq=7, frames=2, orbit=orbit, lon_e=lon, lat_n=lat, same=2, cross=1)]
    spots = [dict(window=key, local_id=f"{orbit}/{seq}/{j}", clock_key=f"{orbit}/2/{seq-4}/{j}",
                  lon_e=lon+np.rad2deg(x/1737400.)/np.cos(np.deg2rad(lat)),
                  lat_n=lat+np.rad2deg((seq-7)*30/1737400.))
             for seq in (7, 8) for j, x in enumerate((-30, 30), 1)]
    links = [dict(window=key, kind="same", a=f"{orbit}/{seq}/1", b=f"{orbit}/{seq}/2",
                  distance_m=60., bin15=6, weight_denominator=2*tracks) for seq in (7, 8)]
    links.append(dict(window=key, kind="cross", a=f"{orbit}/7/1", b=f"{orbit}/8/1",
                      distance_m=30., bin15=0, weight_denominator=tracks))
    return windows, spots, links


def pair(ok=True):
    peak = dict(height_m=0., bias_px=.25, score=.9) if ok else None
    info = dict(status="ok" if ok else "no_overlap", chosen=peak,
                modes=dict(intensity={}, balanced=dict(refined=[peak] if ok else [])),
                sparse=dict(status="none", comparison="unavailable"))
    if not ok:
        return info, {}
    info["counts"] = dict(fixed=TOTAL, common=TOTAL, stereo=TOTAL,
                          **{k: TOTAL for k in s.UPDATES},
                          **{k+"_inside": TOTAL for k in s.SIX[1:]})
    a = {k: geo.FULL.copy() if k in s.BOOL else np.zeros((N, N)) for k in s.MAPS}
    a.update(images=np.zeros((2, N, N)), slopes=np.zeros((2, N, N, 2)), plane_offset_es=np.zeros(3))
    return info, a


def binding(k):
    return dict(split="test", key=k, pids=list(s.PIDS), line0=[0, 51824], lon_E=4.+int(k),
                lat_N=LAT[int(k)-1],
                sparse_geometry=dict(interpolated="checked", stable_64=True, windows_64_m=BOUNDS),
                step_m=1.5, strip_ids=[s.sha((k+i).encode()) for i in ("a", "b")],
                image_sha256=s.sha(k.encode()))


class Synthetic(unittest.TestCase):
    def setUp(self):
        fake = [layout_data(i, tracks=5) for i in range(1, 6)]
        *tables, counts = geo.parse_layout(*(sum(column, []) for column in zip(*fake)))
        self.assertEqual(counts, (5, 5, 10, 20, 10, 5))
        self.enterContext(patch.object(geo, "catalog", return_value=tables))
        self.enterContext(patch.object(s, "sources", return_value={"fixture": "synthetic"}))
        self.enterContext(patch.object(s, "windows", return_value={key: BOUNDS for key in tables[0]}))
        self.root = Path(self.enterContext(TemporaryDirectory(dir=s.HERE)))

    def test_source_contract_on_constant_arrays(self):
        # Only source modules with image-only interfaces. Do not enter a production
        # context, invoke a real estimator, load the station table or call a simulator.
        with patch.object(sys, "path", [str(geo.DATA), str(s.HERE.parent), *sys.path]):
            from eimmart_sim import handoff
            from eimmart_image import contract
            import eimmart_pair as model
            from eimmart_pair import target
            # target.load resolves pinned source definitions and signatures only.
            # Never call runtime.pair, load data, or invoke an estimator.
            rt, identity = target.load()
            self.assertEqual(rt.PIDS, s.PIDS)
            self.assertEqual(identity.count, 12)
            self.assertEqual(target.DEFAULTS, dict(shared=None, solution="grail", timing="pds3",
                                                   bus="v02", head="v07", engine="cspice"))
        self.assertEqual(contract.ARTIFICIAL, s.SCHEMA)
        self.assertEqual((contract.PIDS, contract.METHODS), (s.PIDS, s.METHODS))
        self.assertEqual((contract.TRACKS, contract.COUNT, contract.FRAMES, contract.BEAMS,
                          contract.SAME, contract.CROSS), geo.COUNTS)
        self.assertEqual((model.PIDS, model.METHODS, model.N, model.SPACING),
                         (s.PIDS, s.METHODS, N, geo.GSD))
        self.assertEqual(model.ROOT, s.PROJECT)
        image = np.full((2, 400, 5064), np.nan, np.float32)
        image[:, :, 24:5024] = 1.
        raw = dict(if_image=image, line0=np.array([0, 51824], np.int32), pid=np.array(s.PIDS),
                   lon_E=np.asarray(5.), lat_N=np.asarray(LAT[0]))
        lon, lat, strips = handoff.inputs(raw, model)
        self.assertEqual([st.top for st in strips], [0, 51824])
        self.assertTrue(all(type(st) is model.Strip for st in strips))
        signature(model.solve_pair).bind(None, lon, lat, strips)
        signature(model.independent_route).bind(None, lon, lat, strips, {}, bounds=BOUNDS)
        source = s.HERE.parent/"eimmart_pair/sources.json"
        pins = json.loads(source.read_bytes())["sha256_lf"]
        self.assertTrue(pins)
        for path, digest in pins.items():
            self.assertTrue(path.startswith(("04_月球数据/", "05_算法代码/"))
                            and path.endswith(".py") and ".." not in path)
            self.assertEqual(s.sha((geo.PROJECT/path).read_bytes().replace(b"\r\n", b"\n")), digest)

    def test_artificial_source_inventory(self):
        root = self.root/"fixture"
        data = root/"04_月球数据"
        code = root/"05_算法代码"
        job, pair = code/"eimmart_blind", code/"eimmart_pair"
        orbit, region = data/"eimmart_orbit", data/"eimmart_region"
        protocol = "06_实验与结果/protocols/E020.json"
        plan = json.loads((geo.DATA/"eimmart_sim/plan.json").read_bytes())
        for base, leaves in (
                (job, "predict.py seals.py gate.py score.py nominal.py"),
                (pair, "__init__.py target.py INTERFACE.md"),
                (region, "centers.csv spots.csv edges.csv cameras.csv audit.json exclusion.json"),
                (orbit, "runtime.py contract.py support.py station_windows.csv inputs.csv "
                        "segments.json station_summary.json"),
                (data, "next_orbit/plan.json next_orbit/inputs.py next_orbit/runtime.py "
                       "next_orbit/reference.py orbit/pushbroom.py reiner_orbit/runtime.py "
                       "eimmart_sim/plan.json"), (root, protocol)):
            for leaf in leaves.split():
                path = base/leaf
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture\r\n")
        digest = s.sha(b"fixture\n")
        plan["stations"]["sha256"] = digest
        (data/"eimmart_sim/plan.json").write_bytes(s.encode(plan))
        (root/protocol).write_bytes((geo.PROJECT/protocol).read_bytes())
        for name, pin in (("sources.json", "05_算法代码/eimmart_pair/__init__.py"),
                          ("camera_sources.json", "04_月球数据/eimmart_orbit/runtime.py")):
            (pair/name).write_bytes(s.encode(dict(sha256_lf={pin: digest})))
        with patch.multiple(s, HERE=job, DATA=data, PROJECT=root, REGION=region,
                            INPUTS_SHA_LF=digest, WINDOWS_SHA=s.sha(b"fixture\r\n")):
            src = SOURCE_INVENTORY()
            self.assertEqual(src[pin], digest)
            with patch.object(s, "WINDOWS_SHA", "0"*64):
                with self.assertRaisesRegex(ValueError, "wrong E020 manifest"):
                    SOURCE_INVENTORY()
            (root/pin).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "dependency drift"):
                SOURCE_INVENTORY()
            (pair/"camera_sources.json").unlink()
            with self.assertRaises(FileNotFoundError):
                SOURCE_INVENTORY()

    def test_rejected_peak_still_counts(self):
        result, maps = pair(False)
        peak = dict(height_m=40.1, bias_px=0., score=.9)
        result["chosen"] = peak
        result["modes"]["balanced"]["refined"] = [peak]
        s.check_maps(maps, result)
        receipt = dict(binding=binding("1"), result=result, nominal={})
        rows = score.evaluate(receipt, maps, geo.Layout(5., LAT[0]), (np.zeros((N, N)), 0., "marker"))
        verdict = rows["cases"][0]
        self.assertTrue(verdict["dangerous"])
        self.assertFalse(verdict["qualified"] or verdict["qualified10"])
        self.assertTrue(all(r["prediction_m"] is None for r in rows["edges"]))

    def test_limits(self):
        def case(z=0., bias=0., n=13313, full=True, status="ok"):
            return gate(dict(chosen=dict(height_m=z, bias_px=bias), status=status),
                        0., 0., n, full, 0, False)
        for sign in (-1, 1):
            self.assertTrue(case(20*sign, sign)["qualified"])
            self.assertFalse(case(20.001*sign)["qualified"])
            self.assertFalse(case(bias=1.001*sign)["qualified"])
            self.assertFalse(case(40*sign, 4*sign)["dangerous"])
            self.assertTrue(case(40.001*sign, status="plane_support")["dangerous"])
            self.assertTrue(case(bias=4.001*sign)["dangerous"])
        self.assertFalse(case(n=13312)["qualified"])
        self.assertFalse(case(full=False)["qualified"])
        self.assertFalse(case(status="no_clean_winners")["qualified"])
        reject = gate(pair(False)[0], 0., 0., 0, False, 0, False)
        self.assertIsNone(reject["error_m"])
        self.assertFalse(reject["dangerous"] or reject["qualified"])

    def test_extension_cannot_veto_or_rescue(self):
        rows = [dict(key=k, qualified=k != "5", qualified10=k in "123", dangerous=False)
                for k in s.IDS["test"]]
        verdict = decision("test", rows)
        self.assertTrue(verdict["proceed"])
        self.assertFalse(verdict["extension_pass"])
        self.assertEqual(verdict["extension_losses"], 1)
        self.assertIsNone(decision("dev", rows[:1])["proceed"])
        rows[4]["dangerous"] = True
        self.assertFalse(decision("test", rows)["proceed"])
        rows[4]["dangerous"] = rows[3]["qualified"] = False
        self.assertFalse(decision("test", rows)["proceed"])
        for broken in (rows[:4], rows[:4]+rows[:1], rows[::-1]):
            with self.assertRaises(ValueError):
                decision("test", broken)

    def test_layout_and_disc(self):
        layout = geo.Layout(5., LAT[0])
        plane = np.broadcast_to((np.arange(N)-M)*geo.GSD, (N, N))
        out = layout.apply(plane, geo.FULL)
        self.assertTrue(out["ok"])
        self.assertEqual(len(out["edges"]), 2)
        self.assertAlmostEqual(out["edges"][0]["delta_m"], 60., places=6)
        self.assertEqual(out["endpoints"][1]["clock_key"], "1/2/3/2")
        for col in (M, M+20, M-20):
            mask = geo.FULL.copy()
            mask[M, col] = False
            self.assertFalse(layout.apply(plane, mask)["ok"])
        windows, spots, links = layout_data()
        spots[1]["clock_key"] = "1/2/4/2"
        with self.assertRaises(ValueError):
            geo.parse_layout(windows, spots, links)

    def test_common_replay(self):
        info, maps = pair()
        maps["traditional_inside"][M, M+20] = False
        maps["p_direct"][0, 0] = np.nan
        maps["common"][M, M+20] = maps["common"][0, 0] = False
        info["counts"]["common"] -= 2
        s.check_maps(maps, info)
        nominal = s.nominal(geo.Layout(5., LAT[0]), maps)
        self.assertTrue(all(m["ok"] for m in nominal["common6"].values()))
        self.assertFalse(any(m["ok"] for m in nominal["common"].values()))
        maps["common6"][M, M+20] = False
        with self.assertRaisesRegex(ValueError, "common6"):
            s.check_maps(maps, info)
        maps["common6"][M, M+20] = True
        maps["common"][0, 0] = True
        with self.assertRaisesRegex(ValueError, "common"):
            s.check_maps(maps, info)

    def test_added_height_trust_region(self):
        info, arrays = pair()
        arrays["p_direct"][M, M] = -2.501
        s.check_maps(arrays, info)
        arrays["p_inverse"][M, M] = 2.502
        with self.assertRaisesRegex(ValueError, "solver trust region"):
            s.check_maps(arrays, info)

    def test_reject_replacement_and_duplicates(self):
        info, maps = pair()
        info["chosen"] = dict(info["chosen"], height_m=1.)
        with self.assertRaisesRegex(ValueError, "selected peak"):
            s.check_maps(maps, info)
        seen = set()
        s.binding_valid(binding("1"), "test", "1", seen)
        with self.assertRaisesRegex(ValueError, "repeated"):
            s.binding_valid(dict(binding("1"), key="2"), "test", "2", seen)
        with self.assertRaisesRegex(ValueError, "repeated orbit"):
            s.binding_valid(dict(binding("3"), lon_E=5., lat_N=LAT[0]), "test", "3", seen)
        with self.assertRaisesRegex(ValueError, "development"):
            s.binding_valid(dict(binding("1"), split="dev"), "dev", "1", set())

    def test_opaque_input(self):
        image = np.full((2, 400, 5064), np.nan, np.float32)
        image[:, :, 24:5024] = np.arange(2)[:, None, None]
        data = dict(if_image=image, line0=np.array([0, 51824], np.int32), pid=np.array(s.PIDS),
                    lon_E=np.asarray(5.), lat_N=np.asarray(LAT[0]))
        file = self.root/"image.npz"
        file.write_bytes(s.packed(data))
        meta, _, layout = predict.read_image(file, "test", "1", set())
        self.assertEqual(meta["pids"], list(s.PIDS))
        self.assertEqual(layout.window, "1-7-2")
        file.write_bytes(s.packed(dict(data, extra=np.asarray(1))))
        with self.assertRaisesRegex(ValueError, "NPZ inventory"):
            predict.read_image(file, "test", "1", set())

    def test_sparse_not_a_vote(self):
        args = {"1-7-2": BOUNDS}, geo.Layout(5., LAT[0]), binding("1")
        bounds = predict.sparse_bounds(*args)
        self.assertEqual(bounds, BOUNDS)
        self.assertIsNot(bounds[0], BOUNDS[0])
        with self.assertRaisesRegex(ValueError, "unqualified"):
            predict.sparse_bounds({}, *args[1:])
        data = np.zeros((2, 2, 2))
        model = SimpleNamespace(Strip=lambda a, top: (a, top), solve_pair=lambda *a: pair(False))
        model.independent_route = lambda *a, bounds: dict(a[-1], status="ok")
        with self.assertRaisesRegex(ValueError, "changed dense"):
            predict.run_case(model, {}, args[-1], data, bounds)

    def camera_double(self):
        # No real package import, kernels, site table, sensor output or label files.
        calls = []
        fake = SimpleNamespace()
        class Cameras(dict):
            solution, timing, bus, head, engine = "grail", "pds3", "v02", "v07", "cspice"

        @contextmanager
        def camera_pair():
            calls.append("open")
            cams = Cameras({pid: SimpleNamespace(pid=pid, pitch=-.007, bore=2496., f=701.57,
                            k=1.83e-5, ns=5064, nl=52224, span=(24, 5024)) for pid in s.PIDS})
            backend = SimpleNamespace(count=12)
            backend.ktotal = lambda role: backend.count if role == "ALL" else None
            cams.model = SimpleNamespace(sp=backend, SCENES=dict.fromkeys(s.PIDS))
            cams.coverage = dict.fromkeys(s.PIDS)
            try:
                yield cams
            finally:
                calls.append("closed")
                cams.model.SCENES.clear()
                if not fake.leak:
                    backend.count = 0
                cams.clear()

        fake.leak = False

        def solve(cams, lon, lat, strips):
            self.assertEqual(tuple(cams), s.PIDS)
            self.assertEqual([st.top for st in strips], [0, 51824])
            calls.append("dense")
            result, maps = pair(False)
            result.pop("sparse")
            return result, maps

        def witness(*args, bounds):
            self.assertEqual(bounds, BOUNDS)
            calls.append("sparse")
            return dict(args[-1], sparse=dict(status="none"))

        fake.rt = SimpleNamespace(pair=camera_pair)
        fake.Strip = lambda array, top: SimpleNamespace(data=array, top=top)
        fake.solve_pair, fake.independent_route = solve, witness
        self.enterContext(patch.object(predict, "bind_model", return_value=fake))
        self.enterContext(patch.object(predict, "PROJECT", Path.cwd().resolve()))
        return fake, calls

    def test_synthetic_driver(self):
        fake, calls = self.camera_double()

        def scene(path, split, key, seen):
            meta = binding(key)
            return meta, np.zeros((2, 1, 1)), s.binding_valid(meta, split, key, seen)

        self.enterContext(patch.object(predict, "read_image", side_effect=scene))
        images = self.root/"images"
        for key in s.IDS["test"]:
            (images/key).mkdir(parents=True)
            (images/key/"image.npz").touch()
        package, pin = self.root/"pred", self.root/"seal.txt"
        forbidden = images/"5"/"extra"
        forbidden.touch()
        with self.assertRaisesRegex(ValueError, "extra entries"):
            predict.predict("test", images, package)
        self.assertFalse(calls)
        forbidden.unlink()
        digest = predict.predict("test", images, package)
        self.assertEqual(calls, ["open"]+["dense", "sparse"]*5+["closed"])
        pin.write_text(digest, encoding="ascii")
        root, records = s.verify(package, "test", pin)
        self.assertEqual(root, digest)
        self.assertTrue(all(r["binding"]["sparse_geometry"]["interpolated"] ==
                            "checked" for r, _, _ in records))
        with self.assertRaisesRegex(ValueError, "package exists"):
            predict.predict("test", images, package)
        fake.leak = True
        unclosed = self.root/"unclosed"
        with self.assertRaisesRegex(ValueError, "not cleared"):
            predict.predict("test", images, unclosed)
        self.assertFalse((unclosed/"prediction.json").exists())

    def test_wrong_camera(self):
        fake, _ = self.camera_double()
        with fake.rt.pair() as cams:
            predict.camera_state(cams)
            cams.head = "v06"
            with self.assertRaisesRegex(ValueError, "non-primary"):
                predict.camera_state(cams)
            cams.head = "v07"
            cams.model.sp.count = 11
            with self.assertRaisesRegex(ValueError, "inactive"):
                predict.camera_state(cams)
            cams[s.PIDS[1]].pitch = .007
            with self.assertRaisesRegex(ValueError, "right camera"):
                predict.camera_state(cams)

    def test_whole_fake_delivery(self):
        # Generate flat number arrays only. No upstream simulator, selected site or sensor.
        fake, _ = self.camera_double()

        def solve(cams, lon, lat, strips):
            i = int(lon)-4
            self.assertEqual([int(st.data[0, 24]) for st in strips], [i, i+10])
            result, values = pair(i != 5)
            result.pop("sparse")
            if i == 4:
                # Keep the original six, lose only the added methods at a nominal endpoint.
                values["traditional_inside"][M, M+20] = False
                values["common"][M, M+20] = False
                result["counts"]["common"] -= 1
            return result, values

        fake.solve_pair = solve
        images, truth, package, report = (self.root/k for k in ("images", "truth", "pred", "report"))
        pin = self.root/"seal.sha256"
        image = np.full((2, 400, 5064), np.nan, np.float32)
        for key in s.IDS["test"]:
            (images/key).mkdir(parents=True)
            i = int(key)
            image[:, :, 24:5024] = np.array([i, i+10])[:, None, None]
            np.savez_compressed(images/key/"image.npz", if_image=image, pid=np.array(s.PIDS),
                                line0=np.array([0, 51824], np.int32),
                                lon_E=4.+i, lat_N=LAT[i-1])
        digest = predict.predict("test", images, package)
        pin.write_text(digest+"\r\n", encoding="ascii", newline="")
        self.assertEqual(s.verify(package, "test", pin)[0], digest)
        # Truth markers are built only after acceptance of the entire artificial package.
        for key in s.IDS["test"]:
            (truth/key).mkdir(parents=True)
            i = int(key)
            np.savez(truth/key/"truth.npz", height_m=np.full((N, N), i*.125), spacing_m=1.5,
                     lon_E=4.+i, lat_N=LAT[i-1], row_bias_px=.25)
        h = score.score("test", package, pin, truth, report)
        summary = s.checked_json(report/"summary.json", h)
        self.assertEqual(summary["schema"], "E020.double-right.synthetic.1")
        self.assertEqual(summary["prediction_sha256"], digest)
        self.assertEqual((summary["qualified"], summary["qualified10"],
                          summary["extension_losses"], summary["dangerous"]), (4, 3, 1, 0))
        self.assertTrue(summary["proceed"])
        self.assertFalse(summary["extension_pass"])
        expected = {"cases": 5, "methods": 110, "sectors": 80, "bearings": 120, "edges": 220}
        self.assertEqual(set(summary["artifacts"]), set(expected))
        for name, count in expected.items():
            data = (report/(name+".csv")).read_bytes()
            self.assertEqual(s.sha(data), summary["artifacts"][name])
            records = list(csv.DictReader(data.decode().splitlines()))
            self.assertEqual(len(records), count)
            if name == "cases":
                self.assertEqual(records[4]["status"], "no_overlap")
                self.assertEqual(records[4]["qualified"], "False")
                self.assertEqual(records[3]["support10"], "False")
                self.assertEqual(records[3]["support6"], "True")
            if name == "edges":
                self.assertTrue(all(row["prediction_m"] == "" for row in records if row["key"] == "5"))
        with self.assertRaisesRegex(ValueError, "report exists"):
            score.score("test", package, pin, truth, report)

    def test_anonymous_role_and_latitude(self):
        images = self.root/"scene"
        images.mkdir()
        (images/"image.npz").touch()
        (images/"truth.npz").touch()
        for name in ("image.npz", "truth.npz"):
            with self.assertRaisesRegex(ValueError, "extra entries"):
                s.role_paths(images, "dev", name)
        with self.assertRaisesRegex(ValueError, "latitude band"):
            s.binding_valid(binding("2"), "test", "2", {1})
        with patch.object(s, "DEV_WINDOW", "1-99-3"):
            with self.assertRaisesRegex(ValueError, "development"):
                s.binding_valid(binding("1"), "test", "1", set())
        with patch.object(s, "DEV_WINDOW", "1-7-2"):
            s.binding_valid(dict(binding("1"), split="dev"), "dev", "1", set())
        meta = binding("1")
        layout = geo.Layout(meta["lon_E"], meta["lat_N"])
        with self.assertRaisesRegex(ValueError, "unqualified"):
            s.geometry_valid(meta, layout, {})
        with self.assertRaisesRegex(ValueError, "bounds"):
            s.geometry_valid(meta, layout, {layout.window: [[-5000., 6000.]]})

    def test_synthetic_364_windows(self):
        # The 364 rows are deterministic markers, not a copy of the production table.
        centers, rows = {}, []
        for i in range(364):
            orbit = 99000+i//28
            site = f"{orbit}-{3*i}-3"
            centers[site] = (5.+i/1000, LAT[i%5], 1)
            rows.append(dict(site=site, orbit=orbit, lon_e_deg=5.+i/1000, lat_n_deg=LAT[i%5],
                             stable_64="1", interpolated="checked", windows_64_m=json.dumps(BOUNDS)))
        with patch.object(geo, "catalog", return_value=(centers, {}, {})), \
                patch.object(s, "DEV_WINDOW", rows[0]["site"]):
            self.assertEqual(len(s.eligible_windows(rows)), 364)
            with self.assertRaises(ValueError):
                s.eligible_windows(rows[:-1])
            with self.assertRaises(ValueError):
                s.eligible_windows(reversed(rows))
            with self.assertRaisesRegex(ValueError, "development"):
                s.eligible_windows([dict(rows[0], windows_64_m="[]")]+rows[1:])
            for bounds in ([], [[-4300, 4500]], [[-5000, 3450]], [[-5000, 3500], [4000, 5000]]):
                pool = s.eligible_windows(rows[:-1]+[dict(rows[-1], windows_64_m=json.dumps(bounds))])
                self.assertNotIn(rows[-1]["site"], pool)
            for change in (dict(stable_64="0"), dict(interpolated="unchecked"),
                           dict(windows_64_m="[[-11001,8000]]"), dict(orbit=0)):
                with self.assertRaises(ValueError):
                    s.eligible_windows(rows[:-1]+[dict(rows[-1], **change)])

    def test_geometry_inventory(self):
        windows, spots, links = layout_data()
        self.assertEqual(geo.parse_layout(windows, spots, links)[3], (1, 1, 2, 4, 2, 1))
        with self.assertRaisesRegex(ValueError, "weight"):
            geo.parse_layout(windows, spots, links[:-1]+[dict(links[-1], weight_denominator=2)])
        with self.assertRaisesRegex(ValueError, "edge"):
            geo.parse_layout(windows, spots, links[:-1]+[dict(links[-1], kind="same")])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            geo.parse_layout(windows, spots, links[:-1])

    def test_five_receipts_and_last_file_damage(self):
        package, pin = self.root/"package", self.root/"seal.txt"
        package.mkdir()
        cases = []
        for key in s.IDS["test"]:
            result, maps = pair(key == "1")
            layout = geo.Layout(binding(key)["lon_E"], binding(key)["lat_N"])
            cases.append(s.store_case(package, binding(key), result, maps, layout))
        h = s.header("test", s.sources(), cases)
        digest = s.write_new(package/"prediction.json", s.encode(h))
        pin.write_text(digest, encoding="ascii")
        self.assertEqual(len(s.verify(package, "test", pin)[1]), 5)
        with self.assertRaises(ValueError):
            s.verify(package, "dev", pin)
        with (package/"5/maps.npz").open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "map bytes"):
            s.verify(package, "test", pin)
        with patch.object(score, "label", side_effect=AssertionError("truth opened too soon")):
            with self.assertRaisesRegex(ValueError, "map bytes"):
                score.score("test", package, pin, self.root/"absent", self.root/"report")
        self.assertFalse((self.root/"report").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
