"""R041 冻结前人工接口样本。所有摘要路径只是字符串，不访问文件、资产、门禁例或作业。"""
from copy import deepcopy
from fractions import Fraction
from io import StringIO
import unittest
from unittest.mock import patch

from gate_contract import bind
from identity import HERE, PINS, check_job, encode, sha, specification, unpack
from support import Ledger, STATES
from synthetic import Fixture, job, pack, charts, station_data
from witness import examine

# Kept independent of gate_contract's constants to catch mistaken key names.
TOY = dict(schema="E014.JACKSONPK01.double-right.synthetic.1", split="test", n=5,
           qualified=4, qualified10=3, dangerous=0, primary="common6",
           extension_losses=1, extension_pass=False, proceed=True, prediction_sha256="a"*64,
           artifacts={k: sha(k.encode()) for k in ("cases", "methods", "sectors", "bearings", "edges")})


def adapted(row, change=None):
    # Rebind every digest after intentional faults, so structural tests matter.
    j = job()
    payload = encode(row)
    gate = dict(prediction_sha256=row["prediction_sha256"], summary_sha256=sha(payload))
    j["gate"] = gate.copy()
    lock = dict(id="E014", prediction=j["prediction"], assets_sha256=sha(encode(j["assets"])),
                gate=dict(gate, summary="06_实验与结果/replication/E014_mock/report/summary.json"))
    if change:
        change(lock, j)
    raw = encode(lock)
    j["freeze_sha256"] = sha(raw)
    return raw, payload, j, sha(encode(j))


def mock_partition():
    toy = Fixture(["ok", "no_overlap"])
    ledger = Ledger()
    for station in toy.stations:
        all_keys = station["position"]["point_keys"]
        mapped = station["position"]["key"] == "001"
        enabled = all_keys if mapped else []
        ten = set(enabled[3:])
        masks = dict(common=ten, common6=set(enabled[2:]), fixed=set(enabled[1:]))
        for d in ("circle", "nodes", "box"):
            masks[d+"3"] = masks[d+"6"] = ten
        ledger.add(station, masks, mapped=mapped)
    return ledger.finish()["all_tracks"]


class Transition(unittest.TestCase):
    def test_six_and_ten_are_separate(self):
        for six in (4, 5):
            for ten in range(six+1):
                row = dict(TOY, qualified=six, qualified10=ten,
                           extension_losses=six-ten, extension_pass=ten >= 4)
                got = bind(*adapted(row))
                self.assertEqual(got["extension_pass"], ten >= 4)
        self.assertEqual(bind(*adapted(TOY))["qualified"], 4)
        self.assertEqual(bind(*adapted(TOY, lambda lock, j: lock.update(scoring={}))),
                         bind(*adapted(TOY)))

    def test_gate_fields_and_schema(self):
        faults = (dict(n=4), dict(n=5.), dict(qualified=3, extension_losses=0), dict(qualified=True),
                  dict(qualified10=5, extension_losses=-1, extension_pass=True), dict(qualified10=3.),
                  dict(dangerous=1), dict(dangerous=False), dict(extension_losses=True),
                  dict(proceed=1), dict(proceed=False), dict(extension_pass=0), dict(extension_pass=True),
                  dict(primary="common"), dict(split="dev"), dict(schema="E014.double-right.synthetic.1"),
                  dict(schema="E008.image-only.1"), dict(unlisted=True),
                  dict(artifacts={k+".csv": v for k, v in TOY["artifacts"].items()}),
                  dict(artifacts=dict(TOY["artifacts"], edges="0")))
        for change in faults:
            with self.subTest(change=change), self.assertRaises(ValueError):
                bind(*adapted(dict(TOY, **change)))

    def test_freeze_to_job(self):
        changes = (
            lambda f, j: j["gate"].update(summary=f["gate"]["summary"]),
            lambda f, j: f["gate"].pop("summary"),
            lambda f, j: f["gate"].update(summary="local/worktrees/E014/summary.json"),
            lambda f, j: f["gate"].update(summary="06_实验与结果/replication/E008/summary.json"),
            lambda f, j: f["gate"].update(summary="local/E014/../summary.json"),
            lambda f, j: f["gate"].update(summary_sha256="0"*64),
            lambda f, j: f.update(assets_sha256="d"*64),
            lambda f, j: j.update(scoring={}),
            lambda f, j: j.update(schema="E014.JACKSONPK01.double-right.synthetic.1"),
        )
        for i, change in enumerate(changes):
            with self.subTest(change=i), self.assertRaises(ValueError):
                bind(*adapted(TOY, change))
        lock, payload, j, h = adapted(TOY)
        with self.assertRaisesRegex(ValueError, "summary bytes"):
            bind(lock, payload+b" ", j, h)
        with self.assertRaisesRegex(ValueError, "freeze bytes"):
            bind(lock+b" ", payload, j, h)

    def test_each_source_and_asset(self):
        baseline = job()
        for section, count in (("prediction", 72), ("assets", 28)):
            self.assertEqual(len(baseline[section]), count)
            for name in baseline[section]:
                for mode in ("modify", "drop", "rename"):
                    j = deepcopy(baseline)
                    old = j[section].pop(name)
                    if mode == "modify":
                        j[section][name] = ("b" if old.startswith("a") else "a")+old[1:]
                    elif mode == "rename":
                        j[section][name+".other"] = old
                    with self.subTest(section=section, name=name, mode=mode), self.assertRaises(ValueError):
                        check_job(j, sha(encode(j)))
            j = deepcopy(baseline)
            j[section]["unlisted"] = "c"*64
            with self.assertRaises(ValueError):
                check_job(j, sha(encode(j)))

    def test_early_pins_and_environment(self):
        for k, v in {"jackson_image/predict_track.py":
                     "4c7d76a88dd2901eb5597fe5e3085a67ad65e0cf4ac7c0bdee4377d19d1290a8",
                     "jackson_pair/solver.py":
                     "f9c5c9cf48ec235113593f933c577a2af6f21f321fccd1d12bc14dacfc4218d4"}.items():
            case = job()
            case["prediction"]["05_算法代码/"+k] = v
            with self.assertRaisesRegex(ValueError, "source allowlist"):
                check_job(case, sha(encode(case)))
        for field, bad in (("device", "gpu"), ("threads_per_process", True), ("machine", ""),
                           ("threads_per_process", 2), ("packages", {}), ("spiceypy", "8.4.1")):
            j = job()
            j["environment"][field] = bad
            with self.assertRaises(ValueError):
                check_job(j, sha(encode(j)))

    def test_pressure_limits_and_added_dtype(self):
        s = Fixture(["ok"]).stations[0]
        fields = specification(True, s["position"]["point_keys"])
        self.assertEqual(set(fields["pressure.npz"]), {"disc_m", "full", "key", "axis_m"})
        _, table = station_data(s, True)
        raw, record = pack(table)
        too_long = raw+b"\0"*(2_000_000-len(raw))
        with self.assertRaisesRegex(ValueError, "archive size"):
            unpack(too_long, dict(record, sha256=sha(too_long)), fields["pressure.npz"])
        maps, _ = charts()
        maps["traditional"] = maps["traditional"].astype("<f4")
        with self.assertRaisesRegex(ValueError, "traditional dtype"):
            unpack(*pack(maps), fields["maps.npz"])

    def test_support_partition(self):
        p = mock_partition()
        self.assertEqual(set(p["spots"]), set(STATES))
        self.assertEqual(p["spots"], {"refused": 5, "fixed_missing": 1, "lost_at_six": 1,
                                     "lost_at_ten": 1, "full_ten": 2})
        self.assertEqual([p["same"][k] for k in STATES], [4, 2, 1, 0, 1])
        self.assertEqual([p["cross"][k] for k in STATES], [6, 2, 2, 2, 0])
        for kind in ("same", "cross"):
            self.assertEqual(sum(map(Fraction, p[kind+"_exact"].values())), 1)
        self.assertEqual(p["same_exact"]["refused"], "1/2")
        self.assertEqual(p["same_exact"]["full_ten"], "1/4")

    def test_mock_declarations_only(self):
        # Check that the full job and summary validation never resolves an asset or report path.
        with patch("pathlib.Path.open", side_effect=AssertionError("unapproved file read")), \
                patch("pathlib.Path.stat", side_effect=AssertionError("unapproved probe")):
            bind(*adapted(TOY))
        f = Fixture(["ok", "plane_support", "no_overlap"])
        review = examine(f, f.stations, f.job, f.expected)
        self.assertEqual(review["support"]["common_disc_reasons"], {"full": 5, "empty": 10})
        self.assertFalse(review["job_audit"]["summary_content_checked"])
        self.assertFalse(review["job_audit"]["assets_opened"])
        self.assertNotIn("approved", review)


def record():
    import test_witness
    log = StringIO()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                               for m in (test_witness, __import__(__name__)))
    run = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not run.wasSuccessful() or run.skipped:
        raise RuntimeError(log.getvalue())
    print("SYNTHETIC", run.testsRun, "tests passed")
    f = Fixture(["ok", "plane_support", "no_overlap"])
    report = examine(f, f.stations, f.job, f.expected)
    return dict(revision=PINS["image"], source_sha256=sha(encode(PINS["files"])),
                assets_sha256=sha(encode(PINS["inputs"])), synthetic_only=True,
                signed=False, gate_cases_seen=0, tests_passed=run.testsRun,
                single_declaration_faults=3*(len(PINS["files"])+len(PINS["inputs"])),
                synthetic_summary=bind(*adapted(TOY)), synthetic_partition=mock_partition(),
                toy_status_counts=report["status_counts"], toy_totals=report["totals"],
                toy_common_disc_reasons=report["support"]["common_disc_reasons"],
                max_pressure_error_below_1e_11_m=report["max_pressure_error_m"] < 1e-11,
                implementation={name: sha((HERE/name).read_bytes()) for name in
                                ("identity.py", "logic.py", "discs.py", "support.py", "horizontal.py",
                                 "witness.py", "synthetic.py", "test_witness.py", "preflight.py",
                                 "gate_contract.py", "test_transition.py")})


if __name__ == "__main__":
    payload = encode(record())
    if payload != (HERE/"synthetic_checks.json").read_bytes():
        raise ValueError("synthetic record drift")
    print("synthetic_checks.json", sha(payload))
