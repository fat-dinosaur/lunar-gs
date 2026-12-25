"""Logic checks and deliberately broken receipts. No synthetic sensor images or labels."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nominal import FULL, GSD, HERE, Layout, MID, N, center_disc
import predict
import score
import seals as s


@contextmanager
def scratch():
    with tempfile.TemporaryDirectory(dir=HERE) as name:
        yield Path(name)


def binding():
    dev = json.loads((HERE.parent/"double_right/development_prediction.json").read_bytes())
    return dict(split="dev", key="1", pids=list(s.PIDS), line0=dev["line0"], step_m=GSD,
                lon_E=dev["lon_E"], lat_N=dev["lat_N"], strip_ids=s.DEPS["dev_array_ids"],
                image_sha256=s.IMAGE_SHA)


def refused():
    mode = dict(n_heights=0, n_evaluated=0, status="no_overlap", refined=[])
    return dict(status="no_overlap", chosen=None, modes=dict(intensity=mode, balanced=mode),
                sparse=dict(status="none", support=0, comparison="unavailable"))


def rejection_package(folder):
    root, pin = folder/"package", folder/"seal.sha256"
    root.mkdir()
    meta = binding()
    tag = s.store_case(root, meta, refused(), {}, s.binding_valid(meta, "dev", "1", set()))
    data = s.encode(s.header("dev", s.sources(), [tag]))
    digest = s.write_new(root/"prediction.json", data)
    s.write_new(pin, (digest+"\r\n").encode())
    return root, pin


class Forbidden:
    def __fspath__(self):
        raise AssertionError("attempted to inspect labels before validating every prediction")


class Thresholds(unittest.TestCase):
    @staticmethod
    def at(h, b, n=13313, support=True, status="ok"):
        result = dict(status=status, chosen=dict(height_m=h, bias_px=b))
        return score.gate(result, 0., 0., n, support)

    def test_inclusive_and_strict_boundaries(self):
        for sign in [-1., 1.]:
            self.assertTrue(self.at(sign*20., sign)["qualified"])
            self.assertFalse(self.at(sign*20.0001, 0.)["qualified"])
            self.assertFalse(self.at(0., sign*1.0001)["qualified"])
            self.assertFalse(self.at(sign*40., sign*4.)["dangerous"])
            self.assertTrue(self.at(sign*40.001, 0., status="plane_support")["dangerous"])
            self.assertTrue(self.at(0., sign*4.001)["dangerous"])
        self.assertFalse(self.at(0., 0., 13312)["qualified"])
        self.assertFalse(self.at(0., 0., N*N, False)["qualified"])
        self.assertFalse(self.at(0., 0., status="singular_plane")["qualified"])
        r = score.gate(refused(), 0., 0., 0, False)
        self.assertFalse(r["qualified"] or r["dangerous"])
        self.assertIsNone(r["error_m"])

    def test_frozen_denominator(self):
        rows = [dict(key=k, qualified=k != "5", dangerous=False) for k in s.IDS["test"]]
        self.assertTrue(score.decision("test", rows)["proceed"])
        self.assertIsNone(score.decision("dev", rows[:1])["proceed"])
        rows[4]["dangerous"] = True
        self.assertFalse(score.decision("test", rows)["proceed"])
        rows[4]["dangerous"] = rows[3]["qualified"] = False
        self.assertFalse(score.decision("test", rows)["proceed"])
        for bad in [rows[:-1], rows[::-1], rows[:-1]+[rows[0]], rows+rows[:1]]:
            with self.assertRaisesRegex(ValueError, "denominator"):
                score.decision("test", bad)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.layout = s.binding_valid(binding(), "dev", "1", set())

    def test_continuous_support_and_sign(self):
        r, c = np.indices(FULL.shape)
        z = (c-MID)*GSD
        reference = self.layout.apply(z, FULL)
        self.assertTrue(reference["ok"])
        self.assertAlmostEqual(reference["center_disc_m"], 0.)
        edges = iter(reference["edges"])
        for keys, plans, beam in self.layout.frames:
            for a, b, *_ in plans:
                delta = beam.p[keys.index(b), 0]-beam.p[keys.index(a), 0]
                self.assertAlmostEqual(next(edges)["delta_m"], delta, places=6)
        mask = FULL.copy()
        mask[MID, MID+2] = False
        self.assertIsNone(center_disc(z, mask))
        mask = FULL.copy()
        x, y = self.layout.frames[0][2].p[0]
        mask[MID+round(y/GSD), MID+round(x/GSD)] = False
        broken = self.layout.apply(z, mask)
        self.assertFalse(broken["ok"])
        rows, summary = score.score_edges({}, reference, broken)
        self.assertLess(summary["edges_full"], len(rows))
        self.assertIsNone(summary["edge_mae_weighted_m"])

    def test_weight_and_missing_endpoints(self):
        ref = dict(endpoints=[{}]*3, edges=[
            dict(key_a="a", key_b=b, baseline_m=30., inv_weight=w, bin15=1, delta_m=0.)
            for b, w in (("b", 2), ("c", 6))])
        pred = dict(endpoints=[dict(full=True)]*3, edges=[dict(delta_m=1.), dict(delta_m=-5.)])
        _, result = score.score_edges({}, ref, pred)
        self.assertAlmostEqual(result["edge_mae_weighted_m"], 2.)
        pred["edges"][1]["delta_m"] = None
        self.assertIsNone(score.score_edges({}, ref, pred)[1]["edge_mae_weighted_m"])

    def test_no_maps_keeps_all_rows(self):
        r = dict(binding=binding(), result=refused(), nominal={})
        fields = score.evaluate(r, {}, self.layout, (np.zeros_like(FULL, dtype=float), 0., "-"))
        self.assertEqual(len(fields["methods"]), 12)
        self.assertTrue(all(x["mae_m"] is None and not x["nominal_full"]
                            for x in fields["methods"]))
        self.assertEqual(sum(x["missing"] for x in fields["sectors"]), N*N)
        missing = sum(x["unsupported"] for x in fields["bearings"])
        self.assertEqual(len(fields["edges"]), 12*missing)
        self.assertGreater(missing, 0)

    def test_common_and_orientation(self):
        maps = {"stereo": np.zeros((N, N)), "common": FULL.copy()}
        maps.update({k+"_usable": FULL.copy() for k in s.UPDATES})
        maps["common"][0, MID] = maps["common"][MID, -1] = False
        maps["gs_usable"][MID, -1] = False
        sectors, _ = score.angles("1", maps, [])
        self.assertEqual(sum(x["orientation_lost"] for x in sectors), 1)
        self.assertEqual(sectors[1]["orientation_lost"], 1)
        self.assertEqual(sectors[3]["missing"], 1)


class Seal(unittest.TestCase):
    def must_stop(self, root, pin, split="dev"):
        with self.assertRaises((ValueError, FileNotFoundError)):
            score.score(split, root, pin, Forbidden(), Forbidden())

    def test_separate_digest_and_role(self):
        with scratch() as folder:
            root, pin = rejection_package(folder)
            s.verify(root, "dev", pin)
            self.must_stop(root, pin, "test")
            self.must_stop(root, root/"prediction.json")
            self.must_stop(root, folder/"missing.txt")
            for raw in (b"0"*64, pin.read_bytes()+b"\n", b"bad"):
                pin.write_bytes(raw)
                self.must_stop(root, pin)

    def test_protected_map_and_receipt(self):
        with scratch() as folder:
            root, pin = rejection_package(folder)
            for item in [root/"prediction.json", root/"1/receipt.json", root/"1/maps.npz"]:
                old = item.read_bytes()
                item.write_bytes(old+b"\n")
                self.must_stop(root, pin)
                item.write_bytes(old)
            (root/"1/unexpected").touch()
            self.must_stop(root, pin)

    def test_false_commitment_and_sources(self):
        with scratch() as folder:
            root, pin = rejection_package(folder)
            file = root/"prediction.json"
            original = json.loads(file.read_bytes())
            for field, value in (("split", "test"), ("methods", ["gs"]),
                                 ("n", 0), ("cases", []), ("sources_sha256_lf", {})):
                raw = s.encode({**original, field: value})
                file.write_bytes(raw)
                pin.write_bytes(s.sha(raw).encode())
                self.must_stop(root, pin)

    def test_nominal_mismatch_with_rehashed_receipt(self):
        with scratch() as folder:
            root, pin = rejection_package(folder)
            receipt = root/"1/receipt.json"
            altered = json.loads(receipt.read_bytes())
            altered["nominal"] = {"gs": {"ok": True}}
            receipt.write_bytes(s.encode(altered))
            file = root/"prediction.json"
            header = json.loads(file.read_bytes())
            header["cases"][0]["receipt_sha256"] = s.sha(receipt.read_bytes())
            file.write_bytes(s.encode(header))
            pin.write_bytes(s.sha(file.read_bytes()).encode())
            with self.assertRaisesRegex(ValueError, "nominal replay"):
                score.score("dev", root, pin, Forbidden(), Forbidden())

    def test_file_roles_and_links(self):
        with scratch() as folder:
            with self.assertRaises(ValueError):
                s.separate(folder/"out", folder/"out"/"pin")
            with self.assertRaises(ValueError):
                s.inventory(folder, s.IDS["test"])
            with patch.object(Path, "is_junction", return_value=True):
                with self.assertRaisesRegex(ValueError, "linked"):
                    s.regular(folder)
            with patch.object(Path, "is_symlink", return_value=True):
                with self.assertRaisesRegex(ValueError, "linked"):
                    s.regular(folder)
            with self.assertRaises(FileExistsError):
                file = folder/"once"
                s.write_new(file, b"signed")
                s.write_new(file, b"changed")
            with self.assertRaisesRegex(ValueError, "exists"):
                predict.predict("dev", folder.parent/"unused", folder)

    def test_strict_schema_and_ids(self):
        with self.assertRaises(ValueError):
            s.unpack(s.packed({"x": np.ones(2)}), {"y"}, 1024)
        with self.assertRaises(ValueError):
            s.unpack(s.packed({"x": np.array([None])}), {"x"}, 1024)
        self.assertNotEqual(s.identify(np.zeros(2)), s.identify(np.zeros((2, 1))))
        self.assertNotEqual(s.identify(np.zeros(2)), s.identify(np.zeros(2, "f")))
        with self.assertRaisesRegex(ValueError, "inventory"):
            s.check_maps({"common": FULL}, refused())
        with self.assertRaisesRegex(ValueError, "inventory"):
            s.check_maps({}, dict(status="ok"))
        meta = binding()
        seen = set()
        s.binding_valid(meta, "dev", "1", seen)
        with self.assertRaisesRegex(ValueError, "repeated"):
            s.binding_valid(meta, "dev", "1", seen)
        with self.assertRaisesRegex(ValueError, "leakage"):
            s.binding_valid(dict(meta, split="test"), "test", "1", set())
        with self.assertRaisesRegex(ValueError, "mismatch"):
            s.binding_valid(dict(meta, pids=meta["pids"][::-1]), "dev", "1", set())
        with self.assertRaisesRegex(ValueError, "center"):
            s.binding_valid(dict(meta, lat_N=-90.), "dev", "1", set())


if __name__ == "__main__":
    unittest.main()
