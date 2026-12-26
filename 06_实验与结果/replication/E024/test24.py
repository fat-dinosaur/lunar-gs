"""CPU-only E024 tests. No formal draw, publication or non-development batch."""
from fractions import Fraction as F
import json
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import custodian24 as owner
import audit24 as audit
import predict24 as predictor
import score24 as score
import numpy as np
from paired_batch.public import archive, encode, sha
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
        def decisions(new, base, fixed, dev=False):
            counts = dict(soft=dict(joint=base, certified=64), shift_fixed=dict(joint=fixed, certified=64),
                          shift=dict(joint=new, certified=64))
            return tuple(score.decisions(counts, dev).values())
        self.assertEqual(decisions(48, 40, 44), (True, True, True))
        self.assertEqual(decisions(47, 39, 43), (False, True, True))
        self.assertEqual(decisions(48, 41, 44), (True, False, True))
        self.assertEqual(decisions(48, 40, 45), (True, True, False))
        self.assertEqual(decisions(48, 40, 44, True), (None, None, None))
        rows = [dict(group=i, shift_joint=u, soft_joint=v)
                for i, (u, v) in enumerate([(0, 1), (0, 0), (1, 0), (1, 1), (1, 0)])]
        self.assertEqual(score.paired(rows, "shift", "soft", "joint"),
                         dict(net=1, wins=2, losses=1, ties=2, gained=[2, 4], lost=[0]))

    def test_hidden_branches(self):
        z = np.zeros((33, 33), np.float64)
        u = z.copy()
        u[16, 16] = 13/256
        maps = dict(initial=z, shift=u)
        r = dict(caps=[[1, 16, 16, 26], [1, 16, 17, 52]], worst=[1, 16, 17], fraction=[1, 4])
        self.assertEqual(predictor.fraction(maps, "shift", r)[0], F(1, 4))
        r["caps"][1][-1] += 1
        with self.assertRaisesRegex(ValueError, "minimum"):
            predictor.fraction(maps, "shift", r)
        r["caps"][1] = r["caps"][0]
        with self.assertRaisesRegex(ValueError, "branch"):
            predictor.fraction(maps, "shift", r)
        r["caps"].pop()
        with self.assertRaisesRegex(ValueError, "zero cap"):
            # Motion lies outside the second disk but inside both supports.
            predictor.fraction(maps, "shift", dict(r, caps=[*r["caps"], [1, 18, 18, 0]]))
        u[2, 16] = 1/256
        with self.assertRaisesRegex(ValueError, "motion"):
            predictor.fraction(maps, "shift", r)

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
        raw = predictor.pack(predictor.infer(c, z))
        maps, cert = predictor.output(raw)
        result, _, ranges = score.replay_prediction(raw, c, z)
        xy = audit.membership(result, scene, ranges)
        with self.assertRaisesRegex(ValueError, "true shift"):
            audit.membership(result, scene, {(-1, *xy): (1, 0)})
        with self.assertRaisesRegex(ValueError, "terrain|support"):
            audit.membership(result, dict(scene, truth_m=z), ranges)
        result.branches["shift"].pop()
        with self.assertRaisesRegex(ValueError, "missing live branch"):
            audit.anonymous(result, cert)
        cert["methods"]["soft"]["fraction"] = [2, 8]
        with self.assertRaisesRegex(ValueError, "minimum"):
            predictor.output(archive(**maps, cert=np.frombuffer(encode(cert), np.uint8)))
        _, cert = predictor.output(raw)
        cert["domains"]["shift"]["sha256"] = "0"*64
        bad = archive(**maps, cert=np.frombuffer(encode(cert), np.uint8))
        with self.assertRaisesRegex(ValueError, "sealed forward"):
            score.replay_prediction(bad, c, z)
        maps["shift_fixed"][16, 16] += 1/256
        with self.assertRaisesRegex(ValueError, "bad maps"):
            predictor.output(archive(**maps, cert=np.frombuffer(encode(cert), np.uint8)))

    def test_null_pair(self):
        pair = generate(owner.DEV, 0)[-2:]
        a, b = [predictor.pack(predictor.infer(s["codes"], s["initial_m"])) for s in pair]
        self.assertEqual(a, b)
        maps, cert = predictor.output(a)
        for m in score.SIGNED:
            self.assertEqual(maps[m].tobytes(), maps["initial"].tobytes())
            self.assertEqual(cert["methods"][m]["fraction"], [0, 1])

    def test_ranges(self):
        keys = {"a": 1, "b": 2}
        self.assertEqual(predictor.shard(keys, 2, None), [("b", 2)])
        for a, b in ((0, 1), (2, 1), (1, 3), (True, 1)):
            with self.assertRaises(ValueError):
                predictor.shard(keys, a, b)

    def test_history(self):
        # No git process, no real artefacts, no seed. Simulate snapshots.
        with TemporaryDirectory(dir=owner.HERE) as tmp:
            root = Path(tmp)
            files = ["freeze.json", *owner.STEPS, "reveal.json"]
            tags = [str(i+1)*40 for i in range(len(files))]
            for k in files:
                (root/k).write_bytes(k.encode())
            versions = dict(zip(files, tags))
            def git(command, *args):
                if command == "log":
                    return versions[args[-1]].encode()
                if command == "show":
                    commit, name = args[0].split(":")
                    self.assertLessEqual(versions[name], commit)
                    return name.encode()
                if command == "ls-tree":
                    return b"early" if any(versions[k] <= args[1] for k in args[3:]) else b""
                self.assertEqual(command, "merge-base")
                self.assertLess(args[-2], args[-1])
            with (patch.object(owner, "ROOT", root), patch.object(owner, "HERE", root),
                  patch.object(owner, "FREEZE", root/files[0])):
                for i, rev in enumerate(tags):
                    owner.audit_history(git, rev, i)
                with self.assertRaisesRegex(ValueError, "later"):
                    owner.audit_history(git, tags[4], 3)
                versions["reveal.json"] = tags[2]
                with self.assertRaisesRegex(ValueError, "premature"):
                    owner.audit_history(git, tags[4], 4)

    def test_scope(self):
        files = owner.predict_files()
        self.assertEqual(len(files), 11)
        self.assertTrue(all(name.startswith("code/") for name in files))
        for forbidden in ("paired_relief", "score24", "custod", "test24", "audit", "solver"):
            self.assertFalse(any(forbidden in name for name in files))
        self.assertTrue(set(files.values()).issubset(owner.ROOT/k for k in owner.sources(True)))
        with patch.object(owner, "PLAN", owner.HERE / "absent-plan.md"):
            with self.assertRaises(FileNotFoundError):
                owner.lock()
            self.assertTrue(json.loads(owner.lock(True))["dev"])

    def test_staging_and_rejection(self):
        with TemporaryDirectory(dir=owner.HERE) as tmp:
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
            (work / "code/predict24.py").write_bytes(b"# changed\n")
            with self.assertRaisesRegex(ValueError, "job or code"):
                predictor.verify(work, pin)
            part = folder / "file.part"
            part.write_bytes(b"x")
            predictor.put(folder / "file", b"xy")
            with self.assertRaises(ValueError):
                predictor.put(folder / "file", b"xz")


            part = folder / "other.part"
            part.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "partial"):
                predictor.put(folder / "other", b"right")


def pipeline():
    """Only four existing public development groups. No owner formal commands."""
    with TemporaryDirectory(dir=owner.HERE) as tmp, patch.object(owner, "RUNTIME", Path(tmp)):
        owner.execute("dev")
        folder = Path(tmp)/"dev"
        obj = json.loads((folder/"input.json").read_bytes())
        work, job = folder/"work", obj["job"]
        def predict(*args):
            subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-u", "code/predict24.py",
                            job, *args], check=True, cwd=work)
        predict("predict", "--first", "1", "--last", "3")
        with unittest.TestCase().assertRaisesRegex(ValueError, "inventory"):
            predictor.ledger(work, job)
        target = work/"output/0003.npz"
        complete = target.read_bytes()
        target.rename(target.with_suffix(".npz.part")).write_bytes(complete[:901])
        predict("predict", "--first", "3", "--last", "32")
        if target.read_bytes() != complete:
            raise AssertionError("resume drift")
        predict("seal")
        predict("verify")
        pin = sha((work/"prediction.json").read_bytes())
        with unittest.TestCase().assertRaisesRegex(ValueError, "sealed"):
            predictor.solve(work, job)
        with unittest.TestCase().assertRaisesRegex(ValueError, "wrong prediction"):
            owner.sealed(folder, True, "0"*64)
        o, seal = owner.sealed(folder, True, pin)
        owner.public_recheck(folder, o, seal)
        rows = score.evaluate(folder, pin, True)
        digest = score.save(folder/"scores", *rows)
        summary = rows[-1]
        if (list(map(len, rows[:3])) != [128, 4, 32] or not summary["hard_gate"]
                or any(summary[k] is not None for k in ("h1", "h2", "h3"))
                or score.save(folder/"scores", *rows) != digest):
            raise AssertionError("dev aggregate")
        print("scores", digest, "summary", sha(encode(summary)))
        print(summary["counts"], summary["propagation_totals"])
        for r in rows[2]:
            if r["decreased_contrasts"]:
                print("smaller directed gains", r["case"], r["level"], r["lost_y_x_old_new_256"])
        print("development only", summary["h1"], summary["h2"], summary["h3"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--pipeline"]:
        pipeline()
    else:
        unittest.main(verbosity=2)
