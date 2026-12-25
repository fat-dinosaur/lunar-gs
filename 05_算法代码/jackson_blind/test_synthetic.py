"""纯构造测试。无真实站、相机、文件夹扫描或评分入口。"""
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import predict, nominal as geo, seals as s
    from .gate import decision, gate
else:
    import predict
    import nominal as geo
    import seals as s
    from gate import decision, gate

import numpy as np

N, M = geo.N, geo.MID
TOTAL = N*N


def layout_data(orbit=1):
    key = f"{orbit}-7-1"
    lon = 4.+orbit
    windows = [dict(window=key, first_seq=7, frames=1, orbit=orbit, lon_e=lon, lat_n=0., same=1)]
    spots = [dict(window=key, local_id=f"{orbit}/7/{j}", clock_key=f"{orbit}/2/3/{j}",
                  lon_e=lon+np.rad2deg(x/1737400.), lat_n=0.) for j, x in enumerate((-30, 30), 1)]
    links = [dict(window=key, kind="same", a=f"{orbit}/7/1", b=f"{orbit}/7/2", distance_m=60.,
                  bin15=6, weight_denominator=1), dict(kind="cross")]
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
    return dict(split="test", key=k, pids=list(s.PIDS), line0=[0, 51824], lon_E=4.+int(k), lat_N=0.,
                step_m=1.5, strip_ids=[s.sha((k+i).encode()) for i in ("a", "b")],
                image_sha256=s.sha(k.encode()))


class Synthetic(unittest.TestCase):
    def setUp(self):
        fake = [layout_data(i) for i in range(1, 6)]
        *tables, counts = geo.parse_layout(*(sum(column, []) for column in zip(*fake)))
        self.assertEqual(counts, (5, 5, 5, 10, 5))
        self.enterContext(patch.object(geo, "catalog", return_value=tables))
        self.enterContext(patch.object(s, "sources", return_value={"fixture": "synthetic"}))
        self.root = Path(self.enterContext(TemporaryDirectory(dir=s.HERE)))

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
        layout = geo.Layout(5., 0.)
        plane = np.broadcast_to((np.arange(N)-M)*geo.GSD, (N, N))
        out = layout.apply(plane, geo.FULL)
        self.assertTrue(out["ok"])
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
        nominal = s.nominal(geo.Layout(5., 0.), maps)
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
            s.binding_valid(dict(binding("3"), lon_E=5.), "test", "3", seen)
        with self.assertRaisesRegex(ValueError, "development"):
            s.binding_valid(dict(binding("1"), split="dev"), "dev", "1", set())

    def test_opaque_input(self):
        image = np.full((2, 400, 5064), np.nan, np.float32)
        image[:, :, 24:5024] = np.arange(2)[:, None, None]
        data = dict(if_image=image, line0=np.array([0, 51824], np.int32), pid=np.array(s.PIDS),
                    lon_E=np.asarray(5.), lat_N=np.asarray(0.))
        file = self.root/"image.npz"
        file.write_bytes(s.packed(data))
        meta, _, layout = predict.read_image(file, "test", "1", set())
        self.assertEqual(meta["pids"], list(s.PIDS))
        self.assertEqual(layout.window, "1-7-1")
        file.write_bytes(s.packed(dict(data, extra=np.asarray(1))))
        with self.assertRaisesRegex(ValueError, "NPZ inventory"):
            predict.read_image(file, "test", "1", set())

    def test_sparse_not_a_vote(self):
        window = SimpleNamespace(site="1-7-1", orbit=1, lon_e_deg=5., lat_n_deg=0.,
                                 stable_64=True, windows_64_m=((-4., 6.),))
        args = window, geo.Layout(5., 0.), binding("1")
        bounds = predict.sparse_bounds(*args)
        self.assertEqual(bounds, [[-4., 6.]])
        window.stable_64 = False
        self.assertEqual(predict.sparse_bounds(*args), [])
        window.orbit = 2
        with self.assertRaisesRegex(ValueError, "window geometry"):
            predict.sparse_bounds(*args)
        data = np.zeros((2, 2, 2))
        model = SimpleNamespace(Strip=lambda a, top: (a, top), solve_pair=lambda *a: pair(False))
        model.independent_route = lambda *a, bounds: dict(a[-1], status="ok")
        with self.assertRaisesRegex(ValueError, "changed dense"):
            predict.run_case(model, {}, args[-1], data, bounds)

    def test_synthetic_driver(self):
        # No real package import, kernels, site table, sensor output or label files.
        calls = []
        fake = SimpleNamespace()
        class Cameras(dict):
            solution, timing, bus, engine = "grail", "pds3", "v02", "direct"

        @contextmanager
        def camera_pair():
            calls.append("open")
            cams = Cameras.fromkeys(s.PIDS)
            backend = SimpleNamespace(scan=[1, 2], body={"artificial": True})
            cams.model = SimpleNamespace(sp=backend)
            try:
                yield cams
            finally:
                calls.append("closed")
                backend.scan.clear()
                if not fake.keep_body:
                    backend.body.clear()
                cams.clear()

        fake.keep_body = False

        def solve(cams, lon, lat, strips):
            self.assertEqual(tuple(cams), s.PIDS)
            self.assertEqual([st.top for st in strips], [0, 51824])
            calls.append("dense")
            result, maps = pair(False)
            result.pop("sparse")
            return result, maps

        def witness(*args, bounds):
            self.assertEqual(bounds, [[-5., 10.]])
            calls.append("sparse")
            return dict(args[-1], sparse=dict(status="none"))

        fake.rt = SimpleNamespace(pair=camera_pair)
        fake.Strip = lambda array, top: SimpleNamespace(data=array, top=top)
        fake.solve_pair, fake.independent_route = solve, witness
        windows = {f"{i}-7-1": SimpleNamespace(
            site=f"{i}-7-1", orbit=i, lon_e_deg=4.+i, lat_n_deg=0., stable_64=True,
            windows_64_m=((-5., 10.),), interpolated="seed_line_interval_incomplete")
            for i in range(1, 6)}
        support = SimpleNamespace(read_windows=lambda: windows)
        self.enterContext(patch.dict(sys.modules, {"next_orbit": SimpleNamespace(support=support),
                                                  "next_orbit.support": support}))
        self.enterContext(patch.object(predict, "bind_model", return_value=fake))
        self.enterContext(patch.object(predict, "PROJECT", Path.cwd().resolve()))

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
                            "seed_line_interval_incomplete" for r, _, _ in records))
        with self.assertRaisesRegex(ValueError, "package exists"):
            predict.predict("test", images, package)
        fake.keep_body = True
        unclosed = self.root/"unclosed"
        with self.assertRaisesRegex(ValueError, "not cleared"):
            predict.predict("test", images, unclosed)
        self.assertFalse((unclosed/"prediction.json").exists())

    def test_five_receipts_and_last_file_damage(self):
        package, pin = self.root/"package", self.root/"seal.txt"
        package.mkdir()
        cases = []
        for key in s.IDS["test"]:
            result, maps = pair(key == "1")
            layout = geo.Layout(binding(key)["lon_E"], 0.)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
