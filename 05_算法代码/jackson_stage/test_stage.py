"""Only artificial bytes in a disposable directory below jackson_stage. No actual E008/E014 inputs."""
from contextlib import ExitStack, contextmanager
import copy
import csv
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prediction_stage as p


def put(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    return p.sha(raw)


def artificial_report():
    return dict(schema=p.ARTIFICIAL, n=5, split="test", qualified=4, dangerous=0, proceed=True,
                primary="common6", qualified10=3, extension_losses=1, extension_pass=False,
                prediction_sha256="1"*64, artifacts={name: "2"*64 for name in
                ("cases", "methods", "edges", "sectors", "bearings")})


@contextmanager
def sandbox():
    """Retain path topology, replace all sources, approval data and 28 inputs with fresh stand-ins."""
    with TemporaryDirectory(dir=p.HERE, prefix="artificial_") as tmp, ExitStack() as patches:
        base = Path(tmp).resolve()
        root = base/"copy"
        images, orbit, spice = [base/f"fake_{i}" for i in range(3)]
        patches.enter_context(patch.object(p, "ROOT", root))
        patches.enter_context(patch.object(Path, "cwd", return_value=root))
        pins = copy.deepcopy(p.PINS)
        patches.enter_context(patch.object(p, "PINS", pins))
        for key in p.inventory():
            put(root/key, b"not executable\n")
        item = "05_算法代码/external/guarded.py"
        for name in ("sources.json", "camera_sources.json"):
            put(root/"05_算法代码/jackson_pair"/name, p.encode({"sha256_lf": {item: p.digest(root/item)}}))
        # This fixture has no real Git history. The public checkout proof is tested in check_interfaces.
        patches.enter_context(patch.object(p.snapshot_module(), "verify_checkout", return_value=None))
        table = io.StringIO(newline="")
        writer = csv.writer(table)
        writer.writerow(["solution", "kind", "file", "bytes", "sha256"])
        for name in pins["inputs"]:
            prefix, = [h for h in p.GROUPS if name.startswith(h)]
            short = name[len(prefix):]
            f = (images, orbit, spice)[p.GROUPS.index(prefix)]/short
            raw = ("synthetic bytes for "+short).encode()
            pins["inputs"][name] = put(f, raw)
            if prefix == p.GROUPS[1]:
                writer.writerow(["both", "fake", short, len(raw), p.sha(raw)])
        put(root/p.DATA/"next_orbit/inputs.csv", table.getvalue().encode())
        records = [dict(id=pid, orbit=orbit_id, bytes=528929736, lines=52224, samples=5064, header_bytes=5064,
                        frame="RIGHT", version="v1.9",
                        header_sha256=pins["inputs"][p.GROUPS[1]+pid+".lbl"],
                        label_sha256=pins["inputs"][p.GROUPS[1]+pid+".xml"],
                        image_sha256=pins["inputs"][p.GROUPS[0]+pid+".IMG"])
                   for pid, orbit_id in zip(p.PIDS, (16254, 16256))]
        put(root/p.DATA/"next_images/products.json", p.encode(records))
        pins["fixed"] = {key: p.digest(root/key) for key in pins["fixed"]}
        patches.enter_context(patch.object(p, "PINS_SHA", put(root/p.CODE/"whitelist.json", p.encode(pins))))
        report = artificial_report()
        gate = dict(summary=p.SUMMARY, summary_sha256=put(root/p.SUMMARY, p.encode(report)),
                    prediction_sha256=report["prediction_sha256"])
        lock = dict(id="E014", prediction=p.source_list(root), gate=gate,
                    assets_sha256=p.sha(p.encode(p.inputs(root))), scoring={"not_copied": "3"*64})
        freeze = put(root/p.LOCK, p.encode(lock))
        yield SimpleNamespace(root=root, job=root/p.JOB, lock=lock, freeze=freeze, report=report,
                              sources=dict(images=images, orbit=orbit, spice=spice))


@contextmanager
def staged(job):
    with patch.object(p, "ROOT", job), patch.object(Path, "cwd", return_value=job):
        yield


class TestStage(unittest.TestCase):
    def test_sources_before_assets(self):
        with sandbox() as f:
            paths = tuple(f.sources.values())
            original = p.clean

            def guard(x):
                if any(Path(x).is_relative_to(d) for d in paths):
                    self.fail("probed asset directory before admission")
                return original(x)

            with patch.object(p, "clean", side_effect=guard):
                self.assertEqual(p.preview(f.root)["prediction"], f.lock["prediction"])
                self.assertRaises(ValueError, p.stage, "0"*64, **f.sources)
                for change in ("wrong_pid", "extra", "asset", "summary", "fails"):
                    lock = copy.deepcopy(f.lock)
                    if change == "wrong_pid":
                        lock["id"] = "E008"
                    elif change == "extra":
                        lock["prediction"]["fake.py"] = "0"*64
                    elif change == "asset":
                        lock["assets_sha256"] = "0"*64
                    elif change == "summary":
                        lock["gate"]["summary"] = "../summary.json"
                    else:
                        lock["gate"]["summary_sha256"] = put(f.root/p.SUMMARY, p.encode(dict(f.report, dangerous=1)))
                    self.assertRaises(ValueError, p.stage, put(f.root/p.LOCK, p.encode(lock)), **f.sources)
                self.assertFalse(f.job.exists())

    def test_acceptance_threshold(self):
        r = artificial_report()
        gate = dict(summary=p.SUMMARY, summary_sha256="2"*64, prediction_sha256=r["prediction_sha256"])
        for qualified in (4, 5):
            p.passage(gate, dict(r, qualified=qualified, extension_losses=qualified-3))
        for change in (dict(qualified=3), dict(qualified=6), dict(n=4), dict(n=5.0), dict(dangerous=False),
                       dict(dangerous=1), dict(split="dev"), dict(proceed=1), dict(prediction_sha256="9"*64),
                       dict(artifacts={}), dict(proceed=False), dict(extension_pass=True),
                       dict(qualified10=5), dict(primary="common"), dict(schema="E008.double-right.synthetic.1")):
            self.assertRaises(ValueError, p.passage, gate, dict(r, **change))

    def test_gate_scope(self):
        self.assertEqual(p.summary_location("local/external/E014/artifacts/summary.json"),
                         "local/external/E014/artifacts/summary.json")
        for path in ("local/Worktrees/E014/summary.json", "local/E014/../summary.json",
                     "06_实验与结果/replication/E008_phantoms/report/summary.json", "local/E014/cases.csv"):
            self.assertRaises(ValueError, p.summary_location, path)

    def test_snapshot_and_camera_manifest(self):
        with sandbox() as f:
            with patch.object(p.snapshot_module(), "verify_checkout", side_effect=ValueError("snapshot mismatch")):
                self.assertRaisesRegex(ValueError, "snapshot mismatch", p.stage, f.freeze, **f.sources)
                self.assertFalse(f.job.exists())
            target = f.root/"05_算法代码/jackson_pair/camera_sources.json"
            put(target, p.encode({"sha256_lf": {"unknown": "a"*64}}))
            p.PINS["fixed"]["05_算法代码/jackson_pair/camera_sources.json"] = p.digest(target)
            self.assertRaisesRegex(ValueError, "camera_sources.json", p.source_list, f.root)

    def test_copy_and_seal(self):
        with sandbox() as f:
            h = p.stage(f.freeze, **f.sources)
            self.assertFalse((f.job/p.SUMMARY).exists())
            self.assertFalse((f.job/p.LOCK).exists())
            self.assertNotIn(str(f.root.parent).encode(), (f.job/"job.json").read_bytes())
            self.assertRaises(FileExistsError, p.stage, f.freeze, **f.sources)
            self.assertRaises(ValueError, p.check_stage, h)
            with staged(f.job):
                j = p.check_stage(h, for_prediction=True)
                self.assertEqual(len(j["assets"]), 28)
                self.assertEqual(j["prediction"], f.lock["prediction"])
                self.assertEqual(p.check_stage(h), j)
                self.assertEqual(p.sha(p.encode(j)), h)
                self.assertRaises(ValueError, p.check_stage, "0"*64)
                asset = f.job/next(iter(j["assets"]))
                self.assertFalse(asset.samefile(f.sources["images"]/(p.PIDS[0]+".IMG")))
                put(asset, b"corrupt")
                self.assertRaises(ValueError, p.check_stage, h, for_prediction=True)
                asset.unlink()
                self.assertRaises(ValueError, p.check_stage, h, for_prediction=True)
                self.assertEqual(p.check_stage(h), j)
                put(f.job/"out/436/receipt.json.part", b"synthetic")
                p.check_stage(h)
                put(f.job/"out/437/receipt.json", b"synthetic")
                self.assertRaises(ValueError, p.check_stage, h)

    def test_denied_source(self):
        with sandbox() as f:
            (f.root/p.DATA/"next_orbit/station_windows.csv").unlink()
            self.assertIsNone(p.preview(f.root)["prediction"])
            self.assertRaises(FileNotFoundError, p.stage, f.freeze, **f.sources)
            self.assertFalse(f.job.exists())

    def test_assets_tamper(self):
        with sandbox() as f:
            put(f.sources["images"]/(p.PIDS[0]+".IMG"), b"corrupted")
            self.assertRaises(ValueError, p.stage, f.freeze, **f.sources)
            self.assertFalse((f.job/"job.json").exists())

    def test_sidecar_and_hardlink(self):
        with sandbox() as f:
            h = p.stage(f.freeze, **f.sources)
            with staged(f.job):
                other = f.job/"local/next_images/extra"
                put(other, b"unexpected file")
                self.assertRaises(ValueError, p.check_stage, h)
                other.unlink()
                os.link(f.job/p.CODE/"sensor.py", f.root/"link.py")
                self.assertRaises(ValueError, p.check_stage, h)

    def test_paths(self):
        for name in ("../file", "foo//x", "/x", "a\\b", "N:evil", "abc/./def", "name."):
            self.assertRaises(ValueError, p.relative, name)
        self.assertRaises(ValueError, p.parse, b'{"id":1,"id":2}')
        self.assertRaises(ValueError, p.parse, b'{"n":NaN}')


if __name__ == "__main__":
    unittest.main(verbosity=2)
