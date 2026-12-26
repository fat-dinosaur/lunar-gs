"""Pure stand-ins under this directory. No checkout assets, orbit tables or real observations."""
from contextlib import ExitStack, chdir, contextmanager
from copy import deepcopy
import csv
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prediction_stage as p
from test_gate import artificial_report


def put(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    return p.sha(raw)


def fake_assets(root, roster, folders):
    table = StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["solution", "kind", "file", "bytes", "sha256"])
    special = {v: k for k, v in p.PRIMARY.items()}
    orbit_rows = []
    for name in roster:
        prefix, = [h for h in p.GROUPS if name.startswith(h)]
        short = name[len(prefix):]
        f = folders[p.GROUPS.index(prefix)]/short
        raw = ("synthetic bytes for "+short).encode()
        roster[name] = put(f, raw)
        if prefix == p.GROUPS[1]:
            role = special.get(short, "both")
            kind = "label" if short.endswith((".lbl", ".xml")) else "kernel"
            orbit_rows.append([role, kind, short, len(raw), p.sha(raw)])
    for i, role in enumerate(("regular", "v01", "v06")):
        orbit_rows.append([role, "kernel", f"standin-{i}", 1, "1"*64])
    writer.writerows(sorted(orbit_rows, key=lambda row: row[0] == "v02"))
    put(root/p.DATA/"eimmart_orbit/inputs.csv", table.getvalue().encode())
    records = [dict(id=pid, orbit=orbit_id, bytes=528929736, lines=52224, samples=5064, header_bytes=5064,
                    frame="RIGHT", version="v1.9", attached_exposure="0.422933 <ms>",
                    timing=dict(start_date_time=date+"T00:00:00Z"),
                    header_sha256=roster[p.GROUPS[1]+pid+".lbl"],
                    label_sha256=roster[p.GROUPS[1]+pid+".xml"],
                    image_sha256=roster[p.GROUPS[0]+pid+".IMG"])
               for pid, orbit_id, date in zip(p.PIDS, (14225, 14227), ("2012-07-31", "2012-08-01"))]
    put(root/p.DATA/"eimmart_images/products.json", p.encode(records))


@contextmanager
def sandbox(*, ten=True):
    with TemporaryDirectory(dir=p.HERE, prefix="standin_") as tmp, ExitStack() as ctx:
        base = Path(tmp).resolve()
        root = base/"checkout"
        root.mkdir()
        ctx.enter_context(chdir(root))
        ctx.enter_context(patch.object(p, "ROOT", root))
        ctx.enter_context(patch.object(p.snapshot_module(), "verify_checkout", return_value=None))
        pins = deepcopy(p.PINS)
        ctx.enter_context(patch.object(p, "PINS", pins))
        for name in p.inventory():
            put(root/name, ("fake " + name).encode())
        plan = put(root/p.PROTOCOL, p.encode(dict(id="E022", fixture=True)))
        ctx.enter_context(patch.object(p.contract, "PROTOCOL_CANONICAL", plan))
        folders = [base/f"fake_{i}" for i in range(3)]
        fake_assets(root, pins["inputs"], folders)
        files = [k for k in pins["fixed"] if k.endswith(".py") and "eimmart_pair/" not in k]
        manifests = ("sources.json", "camera_sources.json")
        for folder, size in (("05_算法代码/eimmart_pair/", 23), (p.ENGINE, 30)):
            for name, n in zip(manifests, (size, 10)):
                links = {k: p.digest(root/k) for k in files[:n]}
                extra = {}
                if folder == p.ENGINE and name == "sources.json":
                    upstream = ["05_算法代码/eimmart_pair/"+m for m in manifests]
                    extra = dict(upstream_sha256_lf={k: p.digest(root/k) for k in upstream})
                put(root/folder/name, p.encode(dict(sha256_lf=links, **extra)))
        for group in ("fixed", "engine"):
            pins[group] = {k: p.digest(root/k) for k in pins[group]}
        ctx.enter_context(patch.object(p, "PINS_SHA", put(root/p.CODE/"whitelist.json", p.encode(pins))))
        report = artificial_report(ten=ten)
        summary = put(root/p.SUMMARY, p.encode(report))
        g = dict(summary=p.SUMMARY, summary_sha256=summary, prediction_sha256=report["prediction_sha256"])
        grant = dict(id="E022", scope="image_run", approved=True,
                     protocol_sha256=plan, summary_sha256=summary)
        lock = dict(id="E022", prediction=p.source_list(root), gate=g, authorization=grant,
                    assets_sha256=p.sha(p.encode(p.inputs(root))), scoring={"never": "copied"})
        freeze = put(root/p.LOCK, p.encode(lock))
        yield SimpleNamespace(root=root, job=root/p.JOB, lock=lock, freeze=freeze, report=report,
                              sources=dict(zip(("images", "orbit", "spice"), folders)))


class Stage(unittest.TestCase):
    def test_inventory_scope(self):
        self.assertEqual(len(p.inventory()), 88)
        self.assertEqual(set(p.ENGINE_FILES), {"__init__.py", "bindings.py", "solver.py", "diagnostics.py",
                                                "target.py", "INTERFACE.md", "sources.json", "camera_sources.json"})
        self.assertEqual(p.JOB, "local/external/E022/image_run")
        self.assertTrue(p.PROTOCOL == p.contract.PROTOCOL and p.SCHEMA == p.contract.SCHEMA)
        old = p.parse((p.HERE.parent/"eimmart_stage/whitelist.json").read_bytes())
        for name in ("inputs", "objects", "ancestry"):
            self.assertEqual(p.PINS[name], old[name])
        self.assertEqual({k: v for k, v in old["fixed"].items() if "eimmart_image/" not in k},
                         {k: v for k, v in p.PINS["fixed"].items() if "eimmart_stage/" not in k})
        for name in p.inventory():
            self.assertFalse("eimmart_image/" in name or "E020" in name or "blind/" in name)
        for path in ("../summary.json", "local/external/E020/summary.json",
                     "06_实验与结果/replication/E020_phantoms/report/summary.json",
                     "06_实验与结果/replication/E022/../E020/summary.json"):
            self.assertRaises(ValueError, p.summary_location, path)

    def test_reject_before_assets(self):
        with sandbox() as f:
            original = p.clean

            def guard(path):
                if any(Path(path).is_relative_to(d) for d in f.sources.values()):
                    self.fail("asset touched before release")
                return original(path)

            with patch.object(p, "clean", side_effect=guard):
                self.assertEqual(p.preview(f.root)["prediction"], f.lock["prediction"])
                self.assertRaises(ValueError, p.stage, "0"*64, **f.sources)
                for change in (dict(id="E020"), dict(approval=True), dict(assets_sha256="0"*64),
                               dict(authorization={}), dict(prediction={}), dict(gate={})):
                    pin = put(f.root/p.LOCK, p.encode(dict(f.lock, **change)))
                    self.assertRaises(ValueError, p.stage, pin, **f.sources)
                for change in (dict(approved=1), dict(id="E020"), dict(scope="reuse"),
                               dict(protocol_sha256="0"*64), dict(summary_sha256="0"*64)):
                    lock = deepcopy(f.lock)
                    lock["authorization"].update(change)
                    pin = put(f.root/p.LOCK, p.encode(lock))
                    self.assertRaises(ValueError, p.stage, pin, **f.sources)
                for change in (dict(schema="E020.double-right.synthetic.1"), dict(proceed=False),
                               dict(dangerous=1), dict(n=5), dict(prediction_sha256="9"*64)):
                    lock = deepcopy(f.lock)
                    h = put(f.root/p.SUMMARY, p.encode(dict(f.report, **change)))
                    lock["gate"]["summary_sha256"] = lock["authorization"]["summary_sha256"] = h
                    pin = put(f.root/p.LOCK, p.encode(lock))
                    self.assertRaises(ValueError, p.stage, pin, **f.sources)
                self.assertFalse(f.job.exists())

    def test_changed_plan_or_engine(self):
        with sandbox() as f:
            plan = f.root/p.PROTOCOL
            raw = plan.read_bytes()
            put(plan, p.encode(dict(id="E020")))
            self.assertRaises(ValueError, p.source_list, f.root)
            put(plan, raw)
            old = "05_算法代码/eimmart_pair/"
            for path in (p.ENGINE+"target.py", old+"sources.json", old+"camera_sources.json"):
                part = f.root/path
                data = part.read_bytes()
                put(part, b"changed")
                self.assertRaises(ValueError, p.stage, f.freeze, **f.sources)
                put(part, data)
            name = f.root/p.ENGINE/"sources.json"
            manifest = p.parse(name.read_bytes())
            manifest["upstream_sha256_lf"] = {old+"solver.py": "0"*64}
            p.PINS["engine"][p.ENGINE+"sources.json"] = put(name, p.encode(manifest))
            self.assertRaisesRegex(ValueError, "upstream", p.source_list, f.root)
            self.assertFalse(f.job.exists())

    def test_copy_recheck_and_verify(self):
        with sandbox() as f:
            h = p.stage(f.freeze, **f.sources)
            self.assertFalse((f.job/p.SUMMARY).exists())
            self.assertFalse((f.job/p.LOCK).exists())
            self.assertRaisesRegex(ValueError, "already exists", p.stage, f.freeze, **f.sources)
            with patch.object(p, "ROOT", f.job), chdir(f.job):
                job = p.check_stage(h, for_prediction=True)
                self.assertEqual(len(job["assets"]), 28)
                self.assertEqual(job["prediction"], f.lock["prediction"])
                self.assertEqual(p.check_stage(h), job)
                self.assertRaises(ValueError, p.check_stage, "0"*64)
                changed = deepcopy(job)
                changed["authorization"]["approved"] = False
                fake = put(f.job/"job.json", p.encode(changed))
                self.assertRaisesRegex(ValueError, "authorization", p.check_stage, fake)
                put(f.job/"job.json", p.encode(job))
                asset = f.job/p.GROUPS[0]/(p.PIDS[0]+".IMG")
                put(asset, b"corrupt")
                self.assertRaises(ValueError, p.check_stage, h, for_prediction=True)
                asset.unlink()
                self.assertEqual(p.check_stage(h), job)
                put(f.job/"out/365/receipt.json", b"extra")
                self.assertRaises(ValueError, p.check_stage, h)
            p.verify_release(job, h, f.freeze)
            self.assertRaises(ValueError, p.verify_release, job, h, "0"*64)
            put(f.root/p.SUMMARY, p.encode(dict(f.report, proceed=False)))
            self.assertRaises(ValueError, p.verify_release, job, h, f.freeze)

    def test_six_only_release(self):
        with sandbox(ten=False) as f:
            h = p.stage(f.freeze, **f.sources)
            with patch.object(p, "ROOT", f.job), chdir(f.job):
                job = p.check_stage(h, for_prediction=True)
            self.assertEqual(p.verify_release(job, h, f.freeze), {"common6": True, "common": False})
            job["eligibility"]["common"] = True
            forged = p.sha(p.encode(job))
            self.assertRaises(ValueError, p.verify_release, job, forged, f.freeze)

    def test_invalid_asset_no_job(self):
        with sandbox() as f:
            put(f.sources["images"]/(p.PIDS[0]+".IMG"), b"wrong")
            self.assertRaises(ValueError, p.stage, f.freeze, **f.sources)
            self.assertFalse((f.job/"job.json").exists())

    def test_snapshot_stops_stage(self):
        with sandbox() as f:
            with patch.object(p.snapshot_module(), "verify_checkout", side_effect=ValueError("ancestry")):
                self.assertRaisesRegex(ValueError, "ancestry", p.stage, f.freeze, **f.sources)
            self.assertFalse(f.job.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
