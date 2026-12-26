"""E018 custody checks. Temporary files and development seed only."""
from collections import Counter
from hashlib import sha256
import hmac
import importlib.util
from itertools import product
import json
from pathlib import Path
from shutil import copytree
from struct import pack
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import generate_batch, open_inputs, verify_batch, verify_inputs, reveal
from . import custody
from psf_pairs import generate


HERE = Path(__file__).resolve().parent
DEV = bytes(range(32))
GOLDEN = ("25b3ecc220fd41ddf81bfc900feece5ba007527151eb42ed4dce00a6ec8cbc95",
          "983f66f9ddff881082715f1135b3146403394f788ae8f15f54f586f29447861f")
NAMES = [f"{i:04d}" for i in range(1, 577)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode())
    return digest(path)


class Batch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.hidden, cls.public = cls.root / "private", cls.root / "images"
        if generate_batch(DEV, cls.hidden, cls.public, dev=True, group_count=4) != GOLDEN:
            raise AssertionError("development pins changed")

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.p, self.q = self.base / "p", self.base / "q"

    def test_full_independent_layout(self):
        self.assertIsNone(verify_batch(self.hidden, self.public, *GOLDEN, group_count=4, dev=True))
        self.assertEqual(verify_inputs(self.public, GOLDEN[1], group_count=4, dev=True), NAMES)
        reader = open_inputs(self.public, GOLDEN[1], group_count=4)
        records = reveal(self.hidden, GOLDEN[0], group_count=4, dev=True)
        self.assertEqual(list(records), NAMES)
        self.assertEqual(list(reader), NAMES)
        self.assertEqual(tuple(digest(p / "manifest.json") for p in (self.hidden, self.public)), GOLDEN)
        self.assertEqual((self.hidden / "seed.bin").read_bytes(), DEV)
        self.assertEqual(json.loads((self.hidden / "manifest.json").read_bytes())["image_pin"], GOLDEN[1])
        mapping = json.loads((self.hidden / "mapping.json").read_bytes())
        cases = [json.loads(line) for line in (self.hidden / "worlds.jsonl").read_bytes().splitlines()]
        worlds = {(g,c): row for g in range(4) for c,row in enumerate(generate(DEV, g))}
        self.assertEqual([(r["group"], r["case"]) for r in cases], list(worlds))
        for r in cases:
            reference = worlds[r.pop("group"), r.pop("case")]
            for k, v in r.items():
                if isinstance(v, list):
                    np.testing.assert_array_equal(reference[k], v)
                else:
                    self.assertEqual(reference[k], v)
        ranks = []
        for (g, c), m in product(worlds, (4,8)):
            msg = b"E018/psf_batch/v1/dev/4/" + bytes((g, c, m))
            ranks.append((hmac.new(DEV, msg, sha256).hexdigest(), g, c, m))
        index, stream, duplicate_counts = bytearray(), bytearray(), Counter()
        for key, (_, g, c, m) in zip(NAMES, sorted(ranks), strict=True):
            original, record = worlds[g,c], records[key]
            self.assertEqual(mapping[key], dict(group=g, case=c, m=m))
            self.assertEqual({k: record[k] for k in mapping[key]}, mapping[key])
            self.assertEqual(set(record), set(mapping[key]) | set(original))
            for k, v in original.items():
                if isinstance(v, np.ndarray):
                    np.testing.assert_array_equal(record[k], v)
                else:
                    self.assertEqual(record[k], v)
            n = 2*m+1
            index.extend(pack("<HB", int(key), n))
            window = slice(8-m, 9+m)
            expected = pack(f"<{2*n+1}d", *original["y"][window], *original["z"][window], original["eps"])
            stream.extend(expected)
            duplicate_counts[expected] += 1
            a,b,eps = reader[key]
            self.assertEqual(eps, original["eps"])
            for values,label in ((a,"y"), (b,"z")):
                self.assertEqual(values.dtype, np.float64)
                self.assertIsNone(values.base)
                self.assertTrue(values.flags.c_contiguous and values.flags.owndata)
                np.testing.assert_array_equal(values, original[label][window])
            a[0] = b[0] = np.nan
            self.assertTrue(all(np.isfinite(arr).all() for arr in reader[key][:2]))
        self.assertEqual(Counter(duplicate_counts.values()), {1:480, 6:16})
        self.assertEqual((self.public / "index.bin").read_bytes(), index)
        self.assertEqual((self.public / "requests.bin").read_bytes(), stream)
        self.assertEqual(json.loads((self.public / "manifest.json").read_bytes()),
                         {"dev":True, "index.bin":sha256(index).hexdigest(),
                          "requests.bin":sha256(stream).hexdigest()})

    def test_byte_replay_and_public_isolation(self):
        self.assertEqual(generate_batch(DEV, self.p, self.q, dev=True, group_count=4), GOLDEN)
        for src, dst in ((self.hidden, self.p), (self.public, self.q)):
            self.assertEqual({p.name:p.read_bytes() for p in src.iterdir()},
                             {p.name:p.read_bytes() for p in dst.iterdir()})
        self.p.rename(self.base / "offline")
        spec = importlib.util.spec_from_file_location("public_e018", HERE / "public.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"psf_batch":None, "psf_batch.custody":None, "psf_pairs":None}):
            spec.loader.exec_module(module)
            reader = module.open_inputs(self.q, GOLDEN[1], group_count=4)
            self.assertEqual(list(reader), NAMES)
        self.q.rename(self.base / "away")
        self.assertIn(len(reader["0001"][0]), (9,17))
        self.assertEqual(list(reveal(self.base / "offline", GOLDEN[0], dev=True, group_count=4)), NAMES)

    def test_preflight(self):
        with patch.object(custody, "generate") as build:
            for c in (False, 0, 5, 65, 1.0, "1"):
                with self.assertRaises(ValueError):
                    generate_batch(DEV, self.p, self.q, dev=True, group_count=c)
            with self.assertRaises(PermissionError):
                generate_batch(DEV, self.p, self.q, dev=False, group_count=64)
            with self.assertRaises(ValueError):
                generate_batch(DEV, self.p, self.q, dev=False, group_count=64, approved=True)
            for bad in (dict(dev=0), dict(dev="yes"), dict(dev=True, approved=1)):
                with self.assertRaises(ValueError):
                    generate_batch(DEV, self.p, self.q, group_count=1, **bad)
            with self.assertRaises(ValueError):
                generate_batch(DEV[:31], self.p, self.q, dev=True, group_count=1)
            for p,q in ((self.p,self.p), (self.p,self.p/"q"), (self.q/"p",self.q)):
                with self.assertRaises(ValueError):
                    generate_batch(DEV,p,q,dev=True,group_count=1)
            with self.assertRaises(FileExistsError):
                generate_batch(DEV, self.p, self.public, dev=True, group_count=1)
            build.assert_not_called()
        self.assertEqual(list(self.base.iterdir()), [])

    def test_interrupted_write(self):
        put = custody._put

        def interrupt(path, data):
            if path == self.q / "requests.bin":
                put(path, data[:-1])
                raise OSError("simulated short write")
            put(path, data)

        with patch.object(custody, "_put", side_effect=interrupt), self.assertRaises(OSError):
            generate_batch(DEV, self.p, self.q, dev=True, group_count=1)
        self.assertEqual((self.p / "seed.bin").read_bytes(), DEV)
        for path in self.p,self.q:
            self.assertFalse((path / "manifest.json").exists())
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[1], group_count=1)
        with self.assertRaises(ValueError):
            reveal(self.p, GOLDEN[0], dev=True, group_count=1)
        with self.assertRaises(FileExistsError):
            generate_batch(DEV, self.p, self.q, dev=True, group_count=1)

    def test_missing_extra_link_and_pins(self):
        copytree(self.public, self.q)
        for pin,mode,count in ((GOLDEN[0],True,4), (GOLDEN[1],False,4), (GOLDEN[1],True,3)):
            with self.assertRaises(ValueError):
                open_inputs(self.q, pin, dev=mode, group_count=count)
        extra = self.q / "extra"
        extra.write_bytes(b"")
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[1], group_count=4)
        extra.rename(self.base / "aside")
        (self.base / "hardlink").hardlink_to(self.q / "index.bin")
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[1], group_count=4)
        copytree(self.hidden, self.p)
        (self.p / "mapping.json").rename(self.base / "missing")
        with self.assertRaises(ValueError):
            reveal(self.p, GOLDEN[0], dev=True, group_count=4)

    def test_corruption_even_with_replaced_manifest(self):
        copytree(self.public, self.q)
        idx, data = (self.q / "index.bin").read_bytes(), (self.q / "requests.bin").read_bytes()
        n = idx[2]

        def replace(i, d):
            (self.q / "index.bin").write_bytes(i)
            (self.q / "requests.bin").write_bytes(d)
            return write_json(self.q / "manifest.json", {
                "dev":True, "index.bin":sha256(i).hexdigest(), "requests.bin":sha256(d).hexdigest()})

        for i,d in ((idx[:3]+idx[:3]+idx[6:],data), (idx[:-1],data),
                    (idx,data[:-1]), (idx,data+data[:8]),
                    (idx,pack("<d",0.1)+data[8:]), (idx,pack("<d",np.nan)+data[8:]),
                    (idx,data[:16*n]+pack("<d",0)+data[16*n+8:])):
            pin = replace(i, d)
            with self.assertRaises(ValueError):
                verify_inputs(self.q, pin, group_count=4)
        # A valid sample can pass against a substituted pin. Custody rejects it.
        end = (2*n+1)*8
        other = next(pack(f"<{2*n+1}d", *a, *b, eps)
                     for a,b,eps in open_inputs(self.public, GOLDEN[1], group_count=4).values()
                     if len(a) == n and data[end-8:end] == pack("<d", eps)
                     and data[:8*n] != a.astype("<f8").tobytes())
        swapped = other + data[end:]
        pin = replace(idx, swapped)
        with self.assertRaises(ValueError):
            verify_inputs(self.q, GOLDEN[1], group_count=4)
        self.assertEqual(verify_inputs(self.q, pin, group_count=4), NAMES)
        with self.assertRaises(ValueError):
            verify_batch(self.hidden, self.q, GOLDEN[0], pin, group_count=4, dev=True)

    def test_private_repin_and_duplicates(self):
        copytree(self.hidden, self.p)
        saved = json.loads((self.p / "manifest.json").read_bytes())
        for name in ("mapping.json", "worlds.jsonl", "seed.bin"):
            path = self.p / name
            before = path.read_bytes()
            if name == "mapping.json":
                mapping = json.loads(before)
                mapping["0002"] = mapping["0001"]
                write_json(path, mapping)
            elif name == "worlds.jsonl":
                lines = before.splitlines(keepends=True)
                lines[1] = lines[0]
                path.write_bytes(b"".join(lines))
            else:
                path.write_bytes(before[:-1])
            first = saved["files"][name]
            saved["files"][name] = digest(path)
            pin = write_json(self.p / "manifest.json", saved)
            with self.assertRaises(ValueError):
                reveal(self.p, pin, group_count=4, dev=True)
            saved["files"][name] = first
            path.write_bytes(before)


if __name__ == "__main__":
    unittest.main()
