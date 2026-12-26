"""Only deterministic developer fixtures. No production solver, case, seed, label or kernel."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aperture_blind import gate, predict, score, seal, seals as s
from eimmart_blind import nominal as geo
from eimmart_blind import test_synthetic as markers
from eimmart_blind.gate import gate as single
import numpy as np


def rows(split="test"):
    return [dict(group=g, key=k, new_qualified=True, new_qualified10=True,
                 old_dangerous=False, new_dangerous=False, both_chosen=True,
                 chosen_equal=True, status_equal=True, sparse_equal=True,
                 common6_delta=1, common_delta=1) for g, k in s.order(split)]


class Boundaries(unittest.TestCase):
    def test_exact_limits(self):
        def verdict(height=0., bias=0., n=13313, full=True, status="ok"):
            return single(dict(status=status, chosen=dict(height_m=height, bias_px=bias)),
                          0., 0., n, full, n, full)
        for sign in (-1, 1):
            self.assertTrue(verdict(sign*20., sign)["qualified10"])
            self.assertFalse(verdict(sign*np.nextafter(20., 21.))["qualified"])
            self.assertFalse(verdict(bias=sign*np.nextafter(1., 2.))["qualified"])
            self.assertFalse(verdict(sign*40., sign*4.)["dangerous"])
            self.assertTrue(verdict(sign*np.nextafter(40., 41.), status="rejected")["dangerous"])
            self.assertTrue(verdict(bias=sign*np.nextafter(4., 5.))["dangerous"])
        self.assertFalse(verdict(n=13312)["qualified"])
        self.assertFalse(verdict(full=False)["qualified"])

    def test_quota_and_extension(self):
        for i in (0, 9):
            p = rows()
            p[i].update(new_qualified=False, new_qualified10=False, common6_delta=0, common_delta=0)
            self.assertTrue(gate.decision("test", p)["extension_pass"])
            p[5-i//9*5].update(new_qualified10=False)
            v = gate.decision("test", p)
            self.assertTrue(v["proceed"])
            self.assertFalse(v["extension_pass"])
            p[5-i//9*5].update(new_qualified=False)
            self.assertFalse(gate.decision("test", p)["proceed"])
        p = rows()
        p[0]["common_delta"] = -1
        self.assertTrue(gate.decision("test", p)["proceed"])
        self.assertFalse(gate.decision("test", p)["extension_pass"])

    def test_area_danger_identity_and_denominator(self):
        for change in (dict(old_dangerous=True), dict(new_dangerous=True),
                       dict(both_chosen=False), dict(chosen_equal=False),
                       dict(status_equal=False), dict(common6_delta=-1)):
            p = rows()
            p[0].update(change)
            v = gate.decision("test", p)
            self.assertFalse(v["paired_pass"] or v["proceed"] or v["extension_pass"])
        p = rows()
        p[0]["common6_delta"] = p[1]["common6_delta"] = 0
        self.assertFalse(gate.decision("test", p)["paired_pass"])
        for malformed in (p[:-1], p[::-1], p[5:]+p[:5], p[:5]*2):
            with self.assertRaises(ValueError):
                gate.decision("test", malformed)

    def test_diagnostics_never_vote(self):
        for split in ("dev", "legacy"):
            v = gate.decision(split, rows(split))
            for field in ("proceed", "paired_pass", "paired_pass10", "extension_pass"):
                self.assertIsNone(v[field])

    def test_cohort_track_and_repetition(self):
        for orbit in geo.ORBITS:
            meta = dict(group="a", image_sha256="a"*64, strip_ids=["x", "y"])
            layout = markers.SimpleNamespace(window=f"{orbit}-1-2")
            if orbit not in {1863, 3081, 4124, 4992, 7773, 8296}:
                with self.assertRaises(ValueError):
                    s.cohort_check("test", "a", meta, layout, set())
                continue
            used = set()
            s.cohort_check("test", "a", meta, layout, used)
            meta.update(group="b", image_sha256="b"*64, strip_ids=["z", "w"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                s.cohort_check("test", "b", meta, layout, used)
            layout.window = f"{orbit}-4-2"
            s.cohort_check("test", "b", meta, layout, used)


def stations(split="test"):
    """Batches share tracks but have disjoint clocks, coordinates and keys."""
    sites, spots, edges = [], [], []
    size = len(s.order(split))
    for index in range(size):
        i, shift = index % 5, 10*(index//5)
        orbit = sorted(s.TRACKS[split])[i]
        windows, points, links = markers.layout_data(i+1, tracks=size)
        key = f"{orbit}-{7+shift}-2"
        if split == "dev":
            key = "9686-279-3"
            shift = 279-7
            windows[0].update(frames=3, same=3)
            for p in points[2:]:
                points.append(dict(p, local_id=p["local_id"].replace("/8/", "/9/"),
                                   lat_n=p["lat_n"]-np.rad2deg(60/1737400.)))
            links.append(dict(links[1], a="1/9/1", b="1/9/2"))
            for link in links:
                if link["kind"] == "same":
                    link["weight_denominator"] = 3

        def rename(ident):
            _, seq, channel = map(int, ident.split("/"))
            return f"{orbit}/{seq+shift}/{channel}"

        for row in windows:
            row.update(window=key, orbit=orbit, first_seq=7+shift, lon_e=5.+index)
        for row in points:
            row.update(window=key, local_id=rename(row["local_id"]), lon_e=row["lon_e"]+5*(index//5))
            _, seq, channel = row["local_id"].split("/")
            row["clock_key"] = f"{orbit}/2/{seq}/{channel}"
        for row in links:
            row.update(window=key, a=rename(row["a"]), b=rename(row["b"]))
        sites.extend(windows)
        spots.extend(points)
        edges.extend(links)
    return geo.parse_layout(sites, spots, edges)[:3]


def marker_pair(arm, i):
    # Last pair is rejected after a dangerous peak. One extra-method support is lost.
    result, maps = markers.pair(i != 10)
    result.pop("sparse")
    if i == 10:
        peak = dict(height_m=60., bias_px=0., score=.2)
        result["chosen"] = peak
        result["modes"]["balanced"]["refined"] = [peak]
        return result, maps
    # Gain two cells but lose one, so a positive net gain cannot hide lost support.
    index = (0, slice(0, 2)) if arm == "old" else (0, 2)
    for k in ("stereo_inside", "common6", "common"):
        maps[k][index] = False
    if arm == "new" and i == 6:
        for k in ("traditional_inside", "common"):
            maps[k][geo.MID, geo.MID+20] = False
    result["counts"].update(stereo_inside=int(maps["stereo_inside"].sum()),
                            common=int(maps["common"].sum()))
    return result, maps


class Contract(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=s.HERE)))

    def test_source_contract(self):
        # Read only public legacy source definitions; replace all table inputs with markers.
        old = s.ALG/"eimmart_pair"
        old_files = [*old.glob("*.py"), old/"sources.json", old/"camera_sources.json",
                     old/"INTERFACE.md", *(s.base.HERE/f for f in
                     ("predict.py", "score.py", "seals.py", "nominal.py", "gate.py"))]
        frozen = {p.relative_to(s.PROJECT).as_posix(): s.sha(p.read_bytes().replace(b"\r\n", b"\n"))
                  for p in old_files}
        self.assertEqual(s.sha(s.encode(frozen)), s.OLD_LOCK)
        for name in ("sources.json", "camera_sources.json"):
            pins = json.loads((old/name).read_bytes())["sha256_lf"]
            for k, expected in pins.items():
                frozen[k] = s.sha((s.PROJECT/k).read_bytes().replace(b"\r\n", b"\n"))
                self.assertEqual(frozen[k], expected)
        project = self.root
        alg, data = project/s.ALG.name, project/s.DATA.name
        here, new = alg/s.HERE.name, alg/"aperture_pair"
        protocols = project/"06_实验与结果/protocols"
        for folder, names in (
            (here, "predict.py score.py gate.py seals.py seal.py INTERFACE.md"),
            (new, "__init__.py solver.py bindings.py diagnostics.py target.py INTERFACE.md"),
            (protocols, "E022_实施.md")):
            folder.mkdir(parents=True)
            for name in names.split():
                src = (s.ALG/"aperture_pair"/name).read_bytes() if folder == new else b"fixture\r\n"
                (folder/name).write_bytes(src)
        for id_ in ("E020", "E022"):
            (protocols/(id_+".json")).write_bytes(s.encode(dict(id=id_)))
        (alg/old.name).mkdir()
        for name in ("sources.json", "camera_sources.json"):
            (alg/old.name/name).write_bytes((old/name).read_bytes())
            (new/name).write_bytes((s.ALG/"aperture_pair"/name).read_bytes())
        with patch.object(s.base, "sources", side_effect=frozen.copy), \
             patch.multiple(s, PROJECT=project, ALG=alg, HERE=here, DATA=data):
            inv = s.sources()
            self.assertIn("05_算法代码/aperture_pair/target.py", inv)
            self.assertIn("05_算法代码/eimmart_pair/camera_sources.json", inv)
            lock = json.loads((new/"sources.json").read_bytes())
            lock["upstream_sha256_lf"].pop("05_算法代码/eimmart_pair/camera_sources.json")
            (new/"sources.json").write_bytes(s.encode(lock))
            with self.assertRaisesRegex(ValueError, "aperture dependency"):
                s.sources()
            (new/"sources.json").write_bytes((geo.HERE.parent/"aperture_pair/sources.json").read_bytes())
            (new/"solver.py").write_bytes(b"wrong solver")
            with self.assertRaisesRegex(ValueError, "engine drift"):
                s.sources()
            (new/"target.py").unlink()
            with self.assertRaises(FileNotFoundError):
                s.sources()

    def test_strict_role_layout(self):
        for split in s.GROUPS:
            root = self.root/split
            for group, key in s.order(split):
                folder = root/group/key if split == "test" else root if split == "dev" else root/key
                folder.mkdir(parents=True)
                (folder/"image.npz").touch()
            paths = s.role_paths(root, split, "image.npz")
            self.assertEqual(sum(map(len, paths.values())), len(s.order(split)))
            (folder/"truth.npz").touch()
            with self.assertRaises(ValueError):
                s.role_paths(root, split, "image.npz")

    def test_cardinality_and_binding(self):
        a = s.Arm("x", {}, {("dev", "1"): (dict(binding=dict(line0=1)),)})
        b = s.Arm("y", {}, {("dev", "1"): (dict(binding=dict(line0=2)),)})
        with patch.object(s, "replay_arm", side_effect=[a, b]), patch.object(s.base, "windows"):
            with self.assertRaisesRegex(ValueError, "unpaired input"):
                s.replay(self.root, "dev", {}, dict(old="x", new="y"))
        with self.assertRaisesRegex(ValueError, "wrong arms"):
            s.replay(self.root, "dev", {}, dict(old="x"))

    def test_pins(self):
        pin = self.root/"pin.sha256"
        for data in (b"A"*64, b"a"*64+b"\n\n", b"a"*63, b"\xef\xbb\xbf"+b"a"*64):
            pin.write_bytes(data)
            with self.assertRaises(ValueError):
                s.digest_file(pin)
        for ending in (b"", b"\n", b"\r\n"):
            pin.write_bytes(b"b"*64+ending)
            self.assertEqual(s.digest_file(pin), "b"*64)

    def test_diagnostic_delivery(self):
        # Use the original image loader and generated flat fields. Every row would qualify.
        fixture, _ = markers.Synthetic.camera_double(self)
        self.enterContext(patch.object(s, "PROJECT", Path.cwd().resolve()))
        self.enterContext(patch.object(s, "sources", return_value={"unit": "diagnostics"}))
        self.enterContext(patch.object(predict, "bind_model", return_value=fixture))
        image = np.full((2, 400, 5064), np.nan, np.float32)
        for split in ("dev", "legacy"):
            tables = stations(split)
            self.enterContext(patch.object(geo, "catalog", return_value=tables))
            self.enterContext(patch.object(s.base, "windows", return_value={
                k: markers.BOUNDS for k in tables[0]}))
            img, labels, pkg, out, pin = (self.root/split/v for v in
                                          ("img", "labels", "pkg", "out", "pin.txt"))
            for i, k in enumerate(s.keys(split), 1):
                folder = img if split == "dev" else img/k
                folder.mkdir(parents=True)
                image[:, :, 24:5024] = np.array([i, i+10])[:, None, None]
                np.savez_compressed(folder/"image.npz", if_image=image, pid=np.array(s.base.PIDS),
                                    line0=np.array([0, 51824], np.int32),
                                    lon_E=4.+i, lat_N=markers.LAT[i-1])
            for arm in s.ARMS:
                fixture.solve_pair = lambda cams, lon, lat, strips: marker_pair(arm, int(lon)-4)
                predict.predict(split, arm, img, pkg/arm)
            pin.write_bytes(seal.seal(split, pkg).encode())
            for i, k in enumerate(s.keys(split), 1):
                folder = labels if split == "dev" else labels/k
                folder.mkdir(parents=True)
                np.savez(folder/"truth.npz", height_m=np.full((geo.N, geo.N), i*.125),
                         spacing_m=1.5, lon_E=4.+i, lat_N=markers.LAT[i-1], row_bias_px=.25)
            h = score.score(split, pkg, pin, labels, out)
            summary = s.base.checked_json(out/"summary.json", h)
            self.assertEqual(summary["qualified10"], len(s.keys(split)))
            self.assertTrue(summary["diagnostic"])
            for field in ("proceed", "extension_pass", "paired_pass", "paired_pass10"):
                self.assertIsNone(summary[field])

    def test_modified_masks_and_chosen(self):
        for name in ("common6", "common", "fixed", "prior_inside", "stereo_inside"):
            result, maps = markers.pair()
            maps[name][0, 0] = False
            with self.assertRaises(ValueError):
                s.base.check_maps(maps, result)
        result, maps = markers.pair()
        result["chosen"] = dict(result["chosen"], score=np.nextafter(.9, 1.).item())
        with self.assertRaisesRegex(ValueError, "selected peak"):
            s.base.check_maps(maps, result)

    def test_complete_artificial_replay(self):
        tables = stations()
        self.enterContext(patch.object(geo, "catalog", return_value=tables))
        self.enterContext(patch.object(s.base, "windows", return_value={
            k: markers.BOUNDS for k in tables[0]}))
        self.enterContext(patch.object(s, "sources", return_value={"unit": "artificial only"}))
        self.enterContext(patch.object(s, "PROJECT", Path.cwd().resolve()))
        img, labels, pkg, out, pin = (self.root/v for v in ("img", "labels", "pkg", "out", "pin.txt"))
        fixture, calls = markers.Synthetic.camera_double(self)
        image = np.full((2, 400, 5064), np.nan, np.float32)
        for i, (g, k) in enumerate(s.order("test"), 1):
            (img/g/k).mkdir(parents=True)
            image[:, :, 24:5024] = np.array([i, i+10])[:, None, None]
            np.savez_compressed(img/g/k/"image.npz", if_image=image, pid=np.array(s.base.PIDS),
                                line0=np.array([0, 51824], np.int32),
                                lon_E=4.+i, lat_N=markers.LAT[int(k)-1])
        del image
        pins = []
        for arm in s.ARMS:
            def solve(cams, lon, lat, strips):
                i = int(lon)-4
                self.assertEqual([st.top for st in strips], [0, 51824])
                self.assertEqual([st.data[0, 24] for st in strips], [i, i+10])
                return marker_pair(arm, i)

            fixture.solve_pair = solve
            with patch.object(predict, "bind_model", return_value=fixture) as bind:
                digest = predict.predict("test", arm, img, pkg/arm)
                bind.assert_called_once_with(arm)
            p = self.root/(arm+".sha256")
            p.write_bytes((digest+"\r\n").encode())
            pins.append(p)
        self.assertEqual(calls, (["open"]+["sparse"]*10+["closed"])*2)
        with self.assertRaisesRegex(ValueError, "both arm pins"):
            seal.seal("test", pkg, pins[0])
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            seal.seal("test", pkg, *reversed(pins))
        digest = seal.seal("test", pkg, *pins)
        with self.assertRaises(ValueError):
            seal.seal("test", pkg)
        pin.write_bytes(("0"*64).encode())
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            s.verify(pkg, "test", pin)
        pin.write_bytes(digest.encode())
        with self.assertRaisesRegex(ValueError, "wrong role"):
            s.verify(pkg, "legacy", pin)
        self.assertEqual(s.verify(pkg, "test", pin)[0], digest)
        for i, (g, k) in enumerate(s.order("test"), 1):
            (labels/g/k).mkdir(parents=True)
            np.savez(labels/g/k/"truth.npz", height_m=np.full((geo.N, geo.N), i*.125),
                     spacing_m=1.5, lon_E=4.+i, lat_N=markers.LAT[int(k)-1], row_bias_px=.25)
        summary = s.base.checked_json(out/"summary.json", score.score("test", pkg, pin, labels, out))
        self.assertEqual(summary["prediction_sha256"], digest)
        self.assertEqual(summary["schema"], "E022.paired.synthetic.1")
        self.assertEqual([summary[f] for f in ("n", "qualified", "qualified10", "dangerous")],
                         [10, 9, 8, 1])
        self.assertEqual(summary["domains"]["common6"]["strict"], 9)
        self.assertFalse(summary["proceed"] or summary["extension_pass"] or summary["paired_pass"])
        for arm in s.ARMS:
            record = summary["arms"][arm]
            s.base.checked_json(out/arm/"summary.json", record["summary_sha256"])
            for g in s.GROUPS["test"]:
                path = out/arm/g
                v = s.base.checked_json(path/"summary.json", record["groups"][g]["summary_sha256"])
                for name, n in zip(score.TABLES, (5, 110, 80, 120, 220), strict=True):
                    data = (path/(name+".csv")).read_bytes()
                    self.assertEqual(v["artifacts"][name], s.sha(data))
                    self.assertEqual(len(list(csv.DictReader(data.decode().splitlines()))), n)
        for name in ("pairs", "matched"):
            self.assertEqual(s.sha((out/(name+".csv")).read_bytes()), summary["artifacts"][name])
        pairs = list(csv.DictReader((out/"pairs.csv").read_text(encoding="utf-8").splitlines()))
        self.assertEqual(len(pairs), 10)
        self.assertEqual([pairs[0]["common6_"+k] for k in ("gained", "lost", "delta")], ["2","1","1"])
        self.assertEqual(pairs[-1]["new_dangerous"], "True")
        same = list(csv.DictReader((out/"matched.csv").read_text(encoding="utf-8").splitlines()))
        self.assertEqual(len(same), 160)
        self.assertEqual(same[0]["count"], str(geo.N**2-3))
        self.assertEqual(float(same[0]["new_minus_old_edge_mae_m"]), 0.)
        self.assertEqual(same[-1]["old_edge_mae_m"], "")
        with (pkg/"new/b/5/maps.npz").open("ab") as f:
            f.write(b"x")
        class Unavailable:
            def __fspath__(self):
                raise AssertionError("touched truth too early")
        with self.assertRaisesRegex(ValueError, "map bytes"):
            score.score("test", pkg, pin, Unavailable(), self.root/"bad")
        self.assertFalse((self.root/"bad").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
