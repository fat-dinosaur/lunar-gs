"""Public 1701 only. Never invoke build() or draw an experimental seed."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import holdout as h
import numpy as np


def digest(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                       allow_nan=False)+"\n").encode("utf8")


def fake_order():
    """Reference permutation from the dummy master, computed without module helpers."""
    j = 0
    while True:
        p = list(range(18))
        for m in reversed(range(2, 19)):
            while True:
                key = b"E010.v1/order/"+bytes(32)+j.to_bytes(8, "big")
                j += 1
                word = int(digest(key)[:8], 16)
                if word < (4294967296//m)*m:
                    break
            k = word % m
            p[k], p[m-1] = p[m-1], p[k]
        if all(i//2 != j//2 for i, j in zip(p, p[1:])):
            return [f"{p.index(i)+1:04}" for i in range(18)]


class Demo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=h.HERE)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path = Path(cls.temp.name)
        cls.root = cls.path/"only-1701"
        cls.dest = cls.path/"export"
        cls.report = h.build_demo(cls.root)
        h.export_public(cls.root, cls.dest)

    def test_isolation(self):
        self.assertEqual(self.report["mode"], "demo")
        self.assertEqual(self.report["master_sha256"], digest(bytes(32)))
        with self.assertRaises(ValueError):
            h.verify(self.root)
        with self.assertRaises(ValueError):
            h.verify_public(self.dest)
        with self.assertRaises(ValueError):
            h.verify_public(self.root, demo=True)
        with self.assertRaises(FileExistsError):
            h.build_demo(self.root)
        with self.assertRaises(FileExistsError):
            h.export_public(self.root, self.dest)
        with self.assertRaises(ValueError):
            h.export_public(self.root, self.root/"nested")
        # A complete public copy can be made even when no private directory exists.
        self.assertEqual(h.export_public(self.dest, self.path/"second-export"), self.report)

    def test_fake_rejection(self):
        self.assertEqual(h._unique(iter([1701, 7, 7, 0, 0, 1701, 12]), 3), [7, 0, 12])
        # Force a rejected uint32 in the demo-sized shuffle without changing its output.
        first = (1 << 32)-1
        stream = h._stream(bytes(32), b"order")
        self.assertEqual(h._shuffled(18, iter([first]+[next(stream) for _ in range(2000)])), fake_order())
        self.assertEqual(h.CFG["modes"]["formal"], {"seeds": 96, "count": 96*3*3*2})

    def test_wire(self):
        self.assertEqual({p.name for p in self.dest.iterdir()}, {"inbox", "input.json"})
        self.assertEqual((self.dest/"input.json").read_bytes(), encode(self.report))
        tags = [f"{i:04}" for i in range(1, 19)]
        self.assertEqual(list(self.report["inputs"]), tags)
        self.assertEqual(sorted(p.name for p in (self.dest/"inbox").iterdir()), [i+".npz" for i in tags])
        hashes = []
        for tag in tags:
            raw = (self.dest/"inbox"/(tag+".npz")).read_bytes()
            entry = self.report["inputs"][tag]
            hashes.append(digest(raw))
            self.assertEqual(digest(raw), entry["file_sha256"])
            with ZipFile(io.BytesIO(raw)) as z:
                self.assertEqual(z.comment, b"")
                self.assertEqual(z.namelist(), ["image.npy", "slopes.npy", "spacing_m.npy"])
                for info in z.infolist():
                    self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
                    self.assertEqual(info.comment+info.extra, b"")
                    member = z.read(info)
                    self.assertEqual(np.lib.format.read_magic(io.BytesIO(member)), (1, 0))
                    self.assertEqual(digest(member), entry["arrays"][Path(info.filename).stem])
            with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                for key, shape in (("image", (2, 57, 57)), ("slopes", (2, 2)), ("spacing_m", ())):
                    self.assertEqual(a[key].dtype.str, "<f8")
                    self.assertEqual(a[key].shape, shape)
                    self.assertTrue(a[key].flags.c_contiguous and np.isfinite(a[key]).all())
                self.assertEqual(a["spacing_m"], 1.5)
        self.assertEqual(sorted(Counter(hashes).values()), [1]*12 + [2]*3)

    def test_replay(self):
        self.assertEqual(h.verify(self.root, demo=True), self.report)
        rows = list(h.iter_pairs(self.root, demo=True))
        self.assertEqual([(r["seed"], r["angle"], r["kind"]) for r in rows],
                         [(1701, a, k) for a in (0, 37, 90) for k in ("null", "weak", "pit")])
        self.assertEqual([r[k] for r in rows for k in ("flat_id", "pit_id")], fake_order())
        for row in rows:
            self.assertGreater(abs(int(row["flat_id"])-int(row["pit_id"])), 1)
            self.assertEqual(row["flat"]["height_m"][28, 28], 0.)
            self.assertEqual(row["pit"]["height_m"][28, 28], -2.)
            self.assertEqual(np.array_equal(row["flat"]["image"], row["pit"]["image"]),
                             row["kind"] == "null")
            for key in ("flat", "pit"):
                with np.load(self.dest/"inbox"/(row[key+"_id"]+".npz"), allow_pickle=False) as vals:
                    np.testing.assert_array_equal(vals["image"], row[key]["image"])
                    np.testing.assert_array_equal(vals["slopes"], row[key]["slope"])

    def test_subprocess(self):
        fresh = self.path/"independent-demo"
        # The same interpreter, only the three committed dependencies, dummy seed.
        statements = ("import sys; sys.path.insert(0,sys.argv[1]); import holdout;"
                      "holdout.build_demo(sys.argv[2])")
        subprocess.run([sys.executable, "-I", "-B", "-c", statements, str(h.HERE), str(fresh)], check=True)
        expected = sorted(f.relative_to(self.root) for f in self.root.rglob("*") if f.is_file())
        self.assertEqual(expected, sorted(f.relative_to(fresh) for f in fresh.rglob("*") if f.is_file()))
        for p in expected:
            self.assertEqual((fresh/p).read_bytes(), (self.root/p).read_bytes())

    def test_reject_container(self):
        bad = self.path/"changed-public"
        shutil.copytree(self.dest, bad)
        extra = bad/"inbox/extra.json"
        extra.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            h.verify_public(bad, demo=True)
        extra.unlink()
        path = bad/"inbox/0001.npz"
        with ZipFile(path, "a") as z:
            z.comment = b"X"
        with self.assertRaisesRegex(ValueError, "file hash"):
            h.verify_public(bad, demo=True)
        report = json.loads((bad/"input.json").read_bytes())
        report["inputs"]["0001"]["file_sha256"] = digest(path.read_bytes())
        (bad/"input.json").write_bytes(encode(report))
        with self.assertRaisesRegex(ValueError, "container metadata"):
            h.verify_public(bad, demo=True)

    def test_reject_swapped_twin_labels(self):
        bad = self.path/"changed-private"
        shutil.copytree(self.root, bad)
        path = bad/"private/ledger.json"
        ledger = json.loads(path.read_bytes())
        left, right = fake_order()[:2]
        cases = ledger["cases"]
        self.assertEqual(cases[left]["file_sha256"], cases[right]["file_sha256"])
        cases[left], cases[right] = cases[right], cases[left]
        path.write_bytes(encode(ledger))
        with self.assertRaisesRegex(ValueError, "ledger identity"):
            h.verify(bad, demo=True)
        report = json.loads((bad/"input.json").read_bytes())
        report["ledger_sha256"] = digest(path.read_bytes())
        (bad/"input.json").write_bytes(encode(report))
        with self.assertRaisesRegex(ValueError, "scene identity"):
            h.verify(bad, demo=True)

    def test_reject_derivatives_and_truth(self):
        for label in ("derivative", "terrain"):
            with self.subTest(label=label):
                bad = self.path/label
                shutil.copytree(self.root, bad)
                path = bad/"private/ledger.json"
                ledger = json.loads(path.read_bytes())
                if label == "terrain":
                    truth = ledger["truth_npy_base64"]
                    truth["flat"] = truth["pit"]
                else:
                    ledger["cases"][fake_order()[0]]["arrays"]["dimage_drelief"] = "0"*64
                path.write_bytes(encode(ledger))
                report = json.loads((bad/"input.json").read_bytes())
                report["ledger_sha256"] = digest(path.read_bytes())
                (bad/"input.json").write_bytes(encode(report))
                with self.assertRaisesRegex(ValueError, "(scene|terrain) identity"):
                    h.verify(bad, demo=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
