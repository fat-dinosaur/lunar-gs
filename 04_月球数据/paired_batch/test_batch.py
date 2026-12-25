"""Only the four prescribed development groups. All disposable paths lie under this package."""
from hashlib import sha256
import hmac
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_batch import generate_batch, verify_batch, verify_inputs, reveal
from paired_batch.public import archive
from paired_relief import generate


DEV = bytes(range(32))
GOLDEN = ("02fa788f20865919e45397f9b3a7c7e72c38954e166ae3afd6cbbf23c59bfe1c",
          "7815e75304c1de5a892e2c574b2347f25568f63226c38f3d0d0228c2a72918a7")
NAMES = [f"{i:04d}" for i in range(1, 33)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rewrite(path, obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    path.write_bytes(raw.encode("ascii"))
    return digest(path)


class Batch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.p, self.q = self.base / "custody", self.base / "images"

    def build(self):
        self.assertEqual(generate_batch(DEV, self.p, self.q, dev=True), GOLDEN)

    def test_round_trip(self):
        self.build()
        self.assertIsNone(verify_batch(self.p, self.q, *GOLDEN, dev=True))
        self.assertEqual(verify_inputs(self.q, GOLDEN[1], dev=True), NAMES)
        self.assertEqual(tuple(digest(p / "manifest.json") for p in (self.p, self.q)), GOLDEN)
        self.assertEqual((self.p / "seed.bin").read_bytes(), DEV)
        public = json.loads((self.q / "manifest.json").read_bytes())
        self.assertEqual(public, {k: digest(self.q / (k+".npz")) for k in NAMES})
        hidden = json.loads((self.p / "manifest.json").read_bytes())
        self.assertEqual(hidden["image_pin"], GOLDEN[1])
        self.assertEqual(hidden["files"], {p.name: digest(p) for p in self.p.iterdir()
                                           if p.name != "manifest.json"})
        results = reveal(self.p, GOLDEN[0], dev=True)
        self.assertEqual(list(results), NAMES)
        mapping = json.loads((self.p / "mapping.json").read_bytes())
        ranked = []
        for g in range(4):
            for s in generate(DEV, g):
                msg = (b"E016/paired_batch/v1/dev/" + g.to_bytes(8, "big") + b"/"
                       + s["level"].encode("ascii"))
                ranked.append((hmac.new(DEV, msg, sha256).hexdigest(), g, s))
        for key, (_, g, s) in zip(NAMES, sorted(ranked), strict=True):
            expected = dict(group=g, level=s["level"], metadata=s["metadata"])
            self.assertEqual(mapping[key], expected)
            self.assertEqual(set(results[key]), {"group", "level", "metadata", "truth_m"})
            self.assertEqual({k: results[key][k] for k in expected}, expected)
            np.testing.assert_array_equal(results[key]["truth_m"], s["truth_m"])
            for base, fields, size in ((self.q, ["codes", "initial_m"], 17898),
                                       (self.p, ["truth_m"], 8960)):
                path = base / (key + ".npz")
                self.assertEqual(path.stat().st_size, size)
                with np.load(path, allow_pickle=False) as payload:
                    self.assertEqual(payload.files, fields)
                    for field in fields:
                        self.assertEqual(payload[field].dtype, s[field].dtype)
                        np.testing.assert_array_equal(payload[field], s[field])
        # The four uniform pairs collapse to four duplicate public byte pairs.
        self.assertEqual(len(set(public.values())), 28)

    def test_replay_across_directories(self):
        self.build()
        r, s = self.base / "p2", self.base / "q2"
        self.assertEqual(generate_batch(DEV, r, s, dev=True), GOLDEN)
        for first, second in ((self.p, r), (self.q, s)):
            self.assertEqual({p.name: p.read_bytes() for p in first.iterdir()},
                             {p.name: p.read_bytes() for p in second.iterdir()})

    def test_public_without_custody(self):
        self.build()
        self.p.rename(self.base / "offline")
        with patch.dict(sys.modules, {"paired_batch.custody": None, "paired_relief": None}):
            self.assertEqual(verify_inputs(self.q, GOLDEN[1], dev=True), NAMES)
        self.q.rename(self.base / "away")
        self.assertEqual(list(reveal(self.base / "offline", GOLDEN[0], dev=True)), NAMES)

    def test_wrong_mode_and_no_approval(self):
        with patch("paired_batch.custody._materialize") as build:
            with self.assertRaises(PermissionError):
                generate_batch(DEV, self.p, self.q, dev=False)
            with self.assertRaises(ValueError):
                generate_batch(DEV, self.p, self.q, dev=False, approved=True)
            for kwargs in [dict(dev=0), dict(dev="yes"), dict(dev=True, approved=1)]:
                with self.assertRaises(ValueError):
                    generate_batch(DEV, self.p, self.q, **kwargs)
            with self.assertRaises(ValueError):
                generate_batch(DEV[:31], self.p, self.q, dev=True)
            build.assert_not_called()
        self.assertEqual(list(self.base.iterdir()), [])

    def test_no_overwrite_or_nesting(self):
        for p, q in [(self.p, self.p), (self.p, self.p/"q"), (self.q/"p", self.q)]:
            with self.assertRaises(ValueError):
                generate_batch(DEV, p, q, dev=True)
        self.assertEqual(list(self.base.iterdir()), [])
        self.build()
        for p, q in [(self.p, self.q), (self.p, self.base/"new"), (self.base/"new", self.q)]:
            with self.assertRaises(FileExistsError):
                generate_batch(DEV, p, q, dev=True)
        self.assertFalse((self.base/"new").exists())
        verify_batch(self.p, self.q, *GOLDEN, dev=True)

    def test_wrong_pins_inventory_and_links(self):
        self.build()
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[0], dev=True)
        with self.assertRaises(ValueError):
            reveal(self.p, GOLDEN[1], dev=True)
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[1], dev=False)
        extra = self.q / "extra"
        extra.write_bytes(b"")
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[1], dev=True)
        extra.rename(self.base / "outside")
        link = self.base / "duplicate"
        link.hardlink_to(self.q / "0001.npz")
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[1], dev=True)
        (self.p / "0001.npz").rename(self.base / "missing")
        with self.assertRaises(ValueError):
            reveal(self.p, GOLDEN[0], dev=True)

    def test_public_repin_and_crosscheck(self):
        self.build()
        manifest = self.q / "manifest.json"
        path = self.q / "0001.npz"
        listing = json.loads(manifest.read_bytes())
        with np.load(path, allow_pickle=False) as payload:
            c, z = payload["codes"], payload["initial_m"]
        for raw in [bytes(17898), archive(codes=c, initial_m=z, truth_m=z),
                    archive(codes=c.astype(np.float32), initial_m=z),
                    archive(codes=c, initial_m=np.full_like(z, np.nan)),
                    archive(codes=c+4097, initial_m=z), path.read_bytes()+b"x"]:
            path.write_bytes(raw)
            listing["0001"] = digest(path)
            pin = rewrite(manifest, listing)
            with self.assertRaises(ValueError):
                verify_inputs(self.q, pin, dev=True)
        # A self-consistent public substitution requires the independent private pin to detect.
        path.write_bytes((self.q / "0002.npz").read_bytes())
        listing["0001"] = digest(path)
        pin = rewrite(manifest, listing)
        self.assertEqual(verify_inputs(self.q, pin, dev=True), NAMES)
        with self.assertRaises(ValueError):
            verify_batch(self.p, self.q, GOLDEN[0], pin, dev=True)

    def test_repin_wrong_truth_or_mapping(self):
        self.build()
        manifest = self.p / "manifest.json"
        listing = json.loads(manifest.read_bytes())
        for name, other in [("0001.npz", "0002.npz"), ("mapping.json", None)]:
            target = self.p / name
            original = target.read_bytes()
            if other:
                target.write_bytes((self.p / other).read_bytes())
            else:
                mapping = json.loads(original)
                mapping["0001"], mapping["0002"] = mapping["0002"], mapping["0001"]
                rewrite(target, mapping)
            listing["files"][name] = digest(target)
            wrong_pin = rewrite(manifest, listing)
            with self.assertRaises(ValueError):
                reveal(self.p, wrong_pin, dev=True)
            target.write_bytes(original)
            listing["files"][name] = digest(target)
        self.assertEqual(rewrite(manifest, listing), GOLDEN[0])
        (self.p / "seed.bin").write_bytes(DEV[:31])
        with self.assertRaises(ValueError):
            reveal(self.p, GOLDEN[0], dev=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
