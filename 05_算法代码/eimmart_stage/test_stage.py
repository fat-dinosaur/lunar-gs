"""Only artificial bytes in a disposable directory below eimmart_stage. No actual E008/E020 inputs."""
from contextlib import ExitStack, chdir, contextmanager
import copy
import csv
import io
import os
import sys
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
    """Retain path topology, replace all sources, approval data and inputs with fresh stand-ins."""
    with TemporaryDirectory(dir=p.HERE, prefix="artificial_") as tmp, ExitStack() as patches:
        base = Path(tmp).resolve()
        root = base/"copy"
        images, orbit, spice = [base/f"fake_{i}" for i in range(3)]
        with (p.ROOT/p.DATA/"eimmart_orbit/inputs.csv").open(encoding="utf-8-sig", newline="") as f:
            roles = list(csv.DictReader(f))
        patches.enter_context(patch.object(p, "ROOT", root))
        root.mkdir()
        patches.enter_context(chdir(root))
        pins = copy.deepcopy(p.PINS)
        patches.enter_context(patch.object(p, "PINS", pins))
        for key in p.inventory():
            put(root/key, b"not executable\n")
        item = "05_算法代码/external/guarded.py"
        for name in ("sources.json", "camera_sources.json"):
            put(root/"05_算法代码/eimmart_pair"/name, p.encode({"sha256_lf": {item: p.digest(root/item)}}))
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
        for row in roles:
            short = row["file"]
            raw = ("synthetic bytes for "+short).encode()
            writer.writerow([row["solution"], row["kind"], short, len(raw), p.sha(raw)])
        put(root/p.DATA/"eimmart_orbit/inputs.csv", table.getvalue().encode())
        records = [dict(id=pid, orbit=orbit_id, bytes=528929736, lines=52224, samples=5064, header_bytes=5064,
                        frame="RIGHT", version="v1.9", attached_exposure="0.422933 <ms>",
                        timing=dict(start_date_time=("2012-07-31" if orbit_id == 14225
                                                     else "2012-08-01")+"T00:00:00Z"),
                        header_sha256=pins["inputs"][p.GROUPS[1]+pid+".lbl"],
                        label_sha256=pins["inputs"][p.GROUPS[1]+pid+".xml"],
                        image_sha256=pins["inputs"][p.GROUPS[0]+pid+".IMG"])
                   for pid, orbit_id in zip(p.PIDS, (14225, 14227))]
        put(root/p.DATA/"eimmart_images/products.json", p.encode(records))
        pins["fixed"] = {key: p.digest(root/key) for key in pins["fixed"]}
        patches.enter_context(patch.object(p, "PINS_SHA", put(root/p.CODE/"whitelist.json", p.encode(pins))))
        report = artificial_report()
        gate = dict(summary=p.SUMMARY, summary_sha256=put(root/p.SUMMARY, p.encode(report)),
                    prediction_sha256=report["prediction_sha256"])
        lock = dict(id="E020", prediction=p.source_list(root), gate=gate,
                    assets_sha256=p.sha(p.encode(p.inputs(root))), scoring={"not_copied": "3"*64})
        freeze = put(root/p.LOCK, p.encode(lock))
        yield SimpleNamespace(root=root, job=root/p.JOB, lock=lock, freeze=freeze, report=report,
                              sources=dict(images=images, orbit=orbit, spice=spice))


@contextmanager
def staged(job):
    with patch.object(p, "ROOT", job), chdir(job):
        yield


class TestStage(unittest.TestCase):
    def test_incomplete_freeze_denied(self):
        with sandbox() as f:
            name = p.DATA+"eimmart_orbit/station_windows.csv"
            del p.PINS["fixed"][name]
            p.PINS["at_freeze"] = [name]
            info = p.preview(f.root)
            self.assertIsNone(info["assets_sha256"])
            self.assertIsNone(info["prediction"])
            self.assertEqual(info["pending"], [name])
            with patch.object(p, "checked", side_effect=AssertionError("read freeze too early")):
                self.assertRaisesRegex(ValueError, "pending", p.stage, f.freeze, **f.sources)
            self.assertFalse(f.job.exists())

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
        self.assertEqual(p.ARTIFICIAL, "E020.double-right.synthetic.1")
        for qualified in (4, 5):
            p.passage(gate, dict(r, qualified=qualified, extension_losses=qualified-3))
            p.passage(gate, dict(r, qualified=qualified, qualified10=4,
                                 extension_losses=qualified-4, extension_pass=True))
        for change in (dict(qualified=3), dict(qualified=6), dict(n=4), dict(n=5.0), dict(dangerous=False),
                       dict(dangerous=1), dict(split="dev"), dict(proceed=1), dict(prediction_sha256="9"*64),
                       dict(artifacts={}), dict(proceed=False), dict(extension_pass=True),
                       dict(qualified10=5), dict(primary="common"), dict(schema="E008.double-right.synthetic.1")):
            self.assertRaises(ValueError, p.passage, gate, dict(r, **change))

    def test_gate_scope(self):
        self.assertEqual(p.summary_location("local/external/E020/artifacts/summary.json"),
                         "local/external/E020/artifacts/summary.json")
        for path in ("local/Worktrees/E020/summary.json", "local/E020/../summary.json",
                     "06_实验与结果/replication/E008_phantoms/report/summary.json", "local/E020/cases.csv"):
            self.assertRaises(ValueError, p.summary_location, path)

    def test_history_guard(self):
        h = p.snapshot_module()
        self.assertEqual(len(h.queries(p.ROOT, p.PINS)), 11)
        for group in ("fixed", "objects"):
            fixture = copy.deepcopy(p.PINS)
            key = p.DATA+"next_orbit/plan.json"
            if group == "objects":
                key = fixture["ancestry"][1]+":"+key
            fixture[group][key] = "0"*len(fixture[group][key])
            self.assertRaises(ValueError, h.queries, p.ROOT, fixture)
        for name in ("next_orbit.reference", "eimmart_orbit.contract", "eimmart_orbit.runtime"):
            with patch.dict(sys.modules, {name: object()}):
                self.assertRaisesRegex(ValueError, "before isolation", h.install, p.ROOT, p.PINS)

    def test_snapshot_and_camera_manifest(self):
        with sandbox() as f:
            with patch.object(p.snapshot_module(), "verify_checkout", side_effect=ValueError("snapshot mismatch")):
                self.assertRaisesRegex(ValueError, "snapshot mismatch", p.stage, f.freeze, **f.sources)
                self.assertFalse(f.job.exists())
            target = f.root/"05_算法代码/eimmart_pair/camera_sources.json"
            put(target, p.encode({"sha256_lf": {"unknown": "a"*64}}))
            p.PINS["fixed"]["05_算法代码/eimmart_pair/camera_sources.json"] = p.digest(target)
            self.assertRaisesRegex(ValueError, "camera_sources.json", p.source_list, f.root)

    def test_cross_day_and_main_solution(self):
        with sandbox() as f:
            roster = p.inputs(f.root)
            kernels = {k.removeprefix(p.GROUPS[1]) for k in roster if k.startswith(p.GROUPS[1])}
            self.assertEqual(len(kernels), 16)
            self.assertTrue(set(p.PRIMARY.values()) <= kernels)
            self.assertFalse({"e020_v01.bc", "lrolc_2012182_2012214_v06.bc",
                              "lrorg_2012168_2012260_v01.bsp"} & kernels)
            for name, old, new in (
                ("eimmart_orbit/inputs.csv", b"v07,ck", b"v06,ck"),
                ("eimmart_orbit/inputs.csv", b"e020_v02.bc", b"e020_v03.bc"),
                ("eimmart_orbit/inputs.csv", b"grail,spk", b"regular,spk"),
                ("eimmart_images/products.json", b"2012-08-01", b"2012-07-31"),
                ("eimmart_images/products.json", b"0.422933 ", b"0.42293333333333333 ")):
                path = f.root/p.DATA/name
                raw = path.read_bytes()
                self.assertIn(old, raw)
                p.PINS["fixed"][p.DATA+name] = put(path, raw.replace(old, new))
                self.assertRaises(ValueError, p.inputs, f.root)
                p.PINS["fixed"][p.DATA+name] = put(path, raw)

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
                asset = f.job/p.GROUPS[0]/(p.PIDS[0]+".IMG")
                self.assertFalse(asset.samefile(f.sources["images"]/(p.PIDS[0]+".IMG")))
                put(asset, b"corrupt")
                self.assertRaises(ValueError, p.check_stage, h, for_prediction=True)
                asset.unlink()
                self.assertRaises(ValueError, p.check_stage, h, for_prediction=True)
                self.assertEqual(p.check_stage(h), j)
                put(f.job/"out/364/receipt.json.part", b"synthetic")
                p.check_stage(h)
                put(f.job/"out/365/receipt.json", b"synthetic")
                self.assertRaises(ValueError, p.check_stage, h)

    def test_denied_source(self):
        with sandbox() as f:
            (f.root/p.DATA/"eimmart_orbit/station_windows.csv").unlink()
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
                other = f.job/"local/eimmart_images/extra"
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
