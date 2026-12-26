"""CPU-only E019 tests. No formal draw, publication or non-development batch."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import custodian19 as owner
import predict19 as predictor
import score19 as score
import numpy as np
from paired_batch.public import archive, directory, encode
from paired_relief import LEVELS, generate


class Tests(unittest.TestCase):
    def test_threshold_ties(self):
        cuts = [F(1, 50), 55, F(1, 100), F(1, 4), F(1, 4)]
        self.assertEqual(score.thresholds(*cuts)["joint"], 1)
        for i in range(5):
            below = cuts.copy()
            below[i] -= 1 if i == 1 else F(1, 1 << 80)
            row = score.thresholds(*below)
            self.assertEqual(row["joint"], 0)
            self.assertEqual(row["actual"], int(i == 4))
        self.assertIsNone(score.thresholds(*cuts[:-1], None)["joint"])
        self.assertEqual(score.thresholds(*cuts[:3], -1, 1)["recovered"], 0)

    def test_group(self):
        def flags(level, m):
            strong = level in LEVELS[:4]
            cert = F(1, 4) if m in score.SIGNED else None
            return score.thresholds(int(strong), 55, 1, 1, cert)
        samples = {level: {m: flags(level, m) for m in score.NAMES} for level in LEVELS}
        self.assertEqual(score.group_result(0, samples)["soft_joint"], 1)
        samples["b_hill"]["soft"] = score.thresholds(1, 55, 1, 1, F(1, 5))
        result = score.group_result(0, samples)
        self.assertEqual((result["soft_actual"], result["soft_joint"]), (1, 0))
        del samples["weak_pit"]
        with self.assertRaises(ValueError):
            score.group_result(0, samples)

    def test_decision(self):
        counts = dict(soft=dict(joint=48, certified=49), trend=dict(certified=41))
        self.assertEqual(score.decisions(counts, False), dict(h1=True, h2=True))
        self.assertEqual(score.decisions(counts, True), dict(h1=None, h2=None))
        counts["soft"]["joint"] = 47
        counts["trend"]["certified"] = 42
        self.assertEqual(score.decisions(counts, False), dict(h1=False, h2=False))

    def test_hidden_branches(self):
        a = np.zeros((33, 33), np.int64)
        a[16, 16] = 13
        self.assertEqual(score.certificate(a, {(1, 12): 26, (1, 13): 52}), F(1, 4))
        self.assertLess(score.certificate(a, {(1, 12): 26, (1, 13): 53}), F(1, 4))
        a[2, 16] = 1
        with self.assertRaises(ValueError):
            score.certificate(a, {(1, 12): 52})

    def test_damage_and_null(self):
        z = np.zeros((33, 33), np.int64)
        disk, ring = score.disk_ring((16, 16))
        t = disk.astype(np.int64)*4
        def check(a, level="a_hill", cert=0):
            return score.metrics("test", 0, level, "soft", a, z, t, disk, ring, cert)
        self.assertEqual(check(t//4, cert=F(1, 4))["recovered"], 1)
        with self.assertRaisesRegex(ValueError, "flat"):
            check(t//4, "null_hill")
        with self.assertRaisesRegex(ValueError, "below bound"):
            check(t//4, cert=F(1, 3))
        with self.assertRaisesRegex(ValueError, "overshoot"):
            check(t*2)
        # Both columns safe separately; moving only the anchor breaks a zero contrast.
        t[16, 12] = 4
        with self.assertRaisesRegex(ValueError, "q=1"):
            check(disk.astype(np.int64))

    def test_replay_forgery(self):
        scene = generate(owner.DEV, 0)[0]
        c, z = scene["codes"], scene["initial_m"]
        raw = predictor.pack(z, *predictor.infer(c, z))
        maps, cert = predictor.output(raw)
        score.replay_prediction(raw, c, z)
        cert["soft"]["fraction"] = [1, 1]
        bad = archive(**maps, cert=np.frombuffer(encode(cert), np.uint8))
        with self.assertRaisesRegex(ValueError, "incorrect sealed ratio"):
            predictor.output(bad)
        _, cert = predictor.output(raw)
        cert["soft"]["support_sha256"] = "0"*64
        bad = archive(**maps, cert=np.frombuffer(encode(cert), np.uint8))
        with self.assertRaisesRegex(ValueError, "sealed forward"):
            score.replay_prediction(bad, c, z)
        cert["soft"]["fraction"] = [2, 8]
        with self.assertRaisesRegex(ValueError, "ratio"):
            predictor.output(archive(**maps, cert=np.frombuffer(encode(cert), np.uint8)))

    def test_scope(self):
        files = owner.predict_files()
        self.assertEqual(len(files), 11)
        self.assertTrue(all(name.startswith("code/") for name in files))
        for forbidden in ("paired_relief", "score19", "custod", "test19", "audit", "solver"):
            self.assertFalse(any(forbidden in name for name in files))
        self.assertTrue(set(files.values()).issubset(owner.ROOT/k for k in owner.sources(True)))
        with patch.object(owner, "PLAN", owner.HERE / "absent-plan.md"):
            with self.assertRaises(FileNotFoundError):
                owner.lock()
            self.assertTrue(json.loads(owner.lock(True))["dev"])

    def test_staging_and_rejection(self):
        path = owner.RUNTIME
        directory(path, new=not path.exists()).mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path) as tmp:
            folder = Path(tmp)
            work = folder / "work"
            obj = owner.generate(owner.DEV, folder, True)
            self.assertEqual(obj["private"], "02fa788f20865919e45397f9b3a7c7e72c38954e166ae3afd6cbbf23c59bfe1c")
            self.assertEqual(obj["images"], "7815e75304c1de5a892e2c574b2347f25568f63226c38f3d0d0228c2a72918a7")
            pin = obj["job"]
            predictor.verify(work, pin)
            with self.assertRaises(ValueError):
                predictor.verify(work, "0"*64)
            (work / "output").mkdir()
            with self.assertRaisesRegex(ValueError, "inventory"):
                predictor.ledger(work, pin)
            alias = work / "seed.bin"
            alias.write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "unexpected predictor inputs"):
                predictor.verify(work, pin)
            alias.unlink()
            # Same bytes at a different anonymous key must also fail verification.
            first, second = (work / "images" / f"{k:04}.npz" for k in (1, 2))
            blob = first.read_bytes()
            first.write_bytes(second.read_bytes())
            with self.assertRaises(ValueError):
                predictor.verify(work, pin)
            first.write_bytes(blob)
            (work / "code/predict19.py").write_bytes(b"# changed\n")
            with self.assertRaisesRegex(ValueError, "job or code"):
                predictor.verify(work, pin)
            part = folder / "file.part"
            part.write_bytes(b"x")
            predictor.put(folder / "file", b"xy")
            with self.assertRaises(ValueError):
                predictor.put(folder / "file", b"xz")


if __name__ == "__main__":
    unittest.main(verbosity=2)
