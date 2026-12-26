"""Offline, only public horizontal rows and artificial substitutes, never a held prescription."""
from contextlib import nullcontext
from copy import deepcopy
import csv
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from eimmart_sim import recipes as r, simulate as sim, windows, release20 as owner
from eimmart_sim.handoff import PIDS, METHODS, inputs
from eimmart_sim.development import Fixture, peak_bytes
from next_sim import recipes as ref

np = sim.np


def fake_table(change=None):
    fields = ["site", "orbit", "lon_e_deg", "lat_n_deg", "stable_64", "interpolated", "windows_64_m"]
    content = io.StringIO()
    writer = csv.writer(content)
    writer.writerow(fields)
    rows = [[s, v["orbit"], v["lon"], v["lat"], 1, "checked", "[[-4301,3451]]"]
            for s, v in r.candidates().items()]
    if change:
        change(rows)
    writer.writerows(rows)
    return content.getvalue().encode()


class Gate(unittest.TestCase):
    def setUp(self):
        self.split, (self.case,) = r.load_cases()

    def test_no_held_entry_or_reference_mutation(self):
        self.assertEqual(r.CFG["seed_sha256"], None)
        self.assertEqual(self.case["site"], "9686-279-3")
        self.assertEqual(dict(self.case, site=ref.CFG["development"]["site"]), ref.CFG["development"])
        self.assertNotEqual(PIDS, tuple(ref.CFG["camera"]))
        for f in (lambda: r.load_cases(object()), lambda: r.draw(None, None, None),
                  lambda: sim.generate(None, "test", 1, None)):
            with self.assertRaises(PermissionError):
                f()
        self.case["grade"][0] += .1
        self.assertEqual(r.load_cases()[1][0]["grade"][0], .026)
        with self.assertRaisesRegex(ValueError, "development only"):
            sim.arrays(None, self.case)
        self.assertNotIn("eimmart_orbit.runtime", sys.modules)

    def test_window_table_and_bands(self):
        table = fake_table()
        spans = owner.station_table(table, owner.digest(table))
        self.assertEqual(windows.coverage(spans), [(50, 10), (61, 10), (67, 12), (76, 12), (82, 12)])
        self.assertEqual(len(r.eligible(spans)), 364)
        self.assertEqual(len(set(x["orbit"] for x in r.candidates().values())), 13)
        with self.assertRaisesRegex(ValueError, "SHA"):
            owner.station_table(table+b"\n", owner.digest(table))
        for bad in (lambda x:x.pop(), lambda x:x.reverse(), lambda x:x[0].__setitem__(0, x[1][0]),
                    lambda x:x[0].__setitem__(2, 0), lambda x:x[0].__setitem__(4, 0),
                    lambda x:x[0].__setitem__(5, "missing"), lambda x:x[0].__setitem__(6, "[[0,NaN]]"),
                    lambda x:x[0].__setitem__(6, "[[-11001,0]]")):
            data = fake_table(bad)
            with self.assertRaises(ValueError):
                owner.station_table(data, owner.digest(data))
        for bad in ([], [[-4300., 3500.]], [[-4301., 3450.]], [[-6100., -4700.], [-4350., 3500.]]):
            with self.assertRaises(ValueError):
                r.eligible({**spans, self.case["site"]: bad})
        pop = r.candidates()
        spans = {s:v if pop[s]["orbit"] == 9686 else [] for s, v in spans.items()}
        with self.assertRaisesRegex(ValueError, "distinct"):
            windows.coverage(spans)

    def test_angles_and_grid(self):
        from eimmart_sim import physics, checks
        self.assertIs(checks.inspect, sim.inspect)
        self.assertIs(physics.world, sim.base.world)
        self.assertIs(physics.radiance, sim.base.radiance)
        self.assertEqual(physics.R, sim.R)
        surf = sim.Surface(self.case)
        self.assertTrue(0 < surf.lon0 < np.pi)
        truth = surf.truth()
        self.assertEqual(truth["height_m"].shape, (129, 129))
        self.assertEqual(truth["spacing_m"], 1.5)
        self.assertEqual(truth["height_m"][64, 64], self.case["base_m"])
        for x, y in ((0., 0.), (96., 96.), (-96., 96.), (5200., -250.)):
            q = sim.base.world(*surf.coords(x, y), surf.height(x, y))
            dz, _, a, b = surf.residual(q)
            self.assertLess(max(abs(dz), abs(a-x), abs(b-y)), 1e-7)
        fake = Fixture(surf)
        with self.assertRaises(ValueError):
            sim.native(NS(Cameras=dict), fake)
        self.assertEqual(tuple(fake), PIDS)
        with self.assertRaises(ValueError):
            sim.arrays(dict(reversed(list(fake.items()))), self.case)

    def test_audit_without_seed_or_runtime(self):
        c = NS(span=(24, 5024), nl=52224, project=lambda p:(2500., 20000.),
               pose=lambda l:(sim.base.world(65.75, 24.12, 135000.), None))
        spans, counts = windows.audit(dict.fromkeys(PIDS, c))
        self.assertEqual((len(spans), counts["approved"]), (364, 364))
        self.assertEqual(len(counts["bands_excluding_dev_orbit"]), 5)
        c.project = lambda p: (87.5, 20000.)
        with self.assertRaises(ValueError):
            windows.audit(dict.fromkeys(PIDS, c))
        self.assertEqual(len(windows.intervals(list(range(-10, 11)), lambda z: 2 < abs(z) < 6)), 2)

    def test_image_whitelist(self):
        jp = NS(PIDS=PIDS, METHODS=METHODS, N=129, SPACING=1.5, Strip=lambda x, y:(x, y))
        data = np.full((2, 400, 5064), np.nan, dtype=np.float32)
        data[:, :, 24:5024] = .1
        img = dict(if_image=data, line0=np.array([0, 51824], dtype=np.int32),
                   pid=np.array(PIDS), lon_E=np.array(65.75), lat_N=np.array(24.))
        self.assertEqual(len(inputs(img, jp)[2]), 2)
        for bad in (dict(img, truth=1), dict(img, pid=img["pid"][::-1]),
                    dict(img, line0=np.array([1, 51825], dtype=np.int32))):
            with self.assertRaises(ValueError):
                inputs(bad, jp)
        data[0, 1, 23] = 0.
        with self.assertRaises(ValueError):
            inputs(img, jp)

    def test_owner_validation_with_placeholders(self):
        # Fabricated keys only. No call to the actual random sampler with a valid seed.
        stations = {str(i):dict(orbit=100+i, lat=i+.5) for i in range(6)}
        blank = [dict(site=str(i)) for i in range(5)]
        owner.validate_selection(blank, stations, "5", range(6))
        for key, value in (("orbit", 100), ("orbit", 105), ("lat", 4.3)):
            bad = deepcopy(stations)
            bad["1"][key] = value
            with self.assertRaises(ValueError):
                owner.validate_selection(blank, bad, "5", range(6))
        with self.assertRaisesRegex(ValueError, "seed mismatch"):
            owner._select(b"", dict(seed_sha256="0"*64), {})
        for token in ("", "G"*64, "0"*63):
            with self.assertRaises(ValueError):
                owner.sha(token)

    def test_private_checkpoint_resume(self):
        # Byte strings only. No images, real or rendered, no seed file, no score or camera.
        storage = owner.old
        r.CACHE.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=r.CACHE) as tmp:
            vault = Path(tmp)/"v"
            images = Path(tmp)/"i"
            calls = []
            def stub(_, i):
                calls.append(i)
                if calls == [1, 2, 3]:
                    raise InterruptedError("artificial outage")
                return f"input{i}".encode(), f"hidden{i}".encode(), {"synthetic": True}
            binding = dict(trial="synthetic", count=5)
            with self.assertRaises(InterruptedError):
                storage.batch(vault, images, binding, range(1, 6), nullcontext, stub)
            self.assertFalse(images.exists())
            stamp = storage.batch(vault, images, binding, range(1, 6), nullcontext, stub)
            self.assertEqual(calls, [1, 2, 3, 3, 4, 5])
            self.assertEqual(storage.batch(vault, images, binding), stamp)
            self.assertEqual([x.name for x in (images/"1").iterdir()], ["image.npz"])
            self.assertFalse((images/"1/image.npz").samefile(vault/"1/image.npz"))
            with self.assertRaises(ValueError):
                storage.batch(vault, images, dict(binding, trial="different"))
            (images/"1/image.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                storage.batch(vault, images, binding)
        self.assertLessEqual(peak_bytes(), 800_000_000)


if __name__ == "__main__":
    unittest.main()
