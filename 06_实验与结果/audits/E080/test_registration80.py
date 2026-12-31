"""Public, read-only E080 acceptance. No training, camera files, or scoring inputs."""
from argparse import Namespace
from collections import Counter
import csv
from math import nextafter, inf
from pathlib import Path
import random
from statistics import median
import struct
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
sys.path.insert(0, str(ROOT/"05_算法代码/ellipsoid_gs"))
import lunar
import archive80  # Frozen comparator and in-memory table checks only.

HOME = lunar.RECORDS/"E080"
R = lunar.EX/"reviews/R393"
CLAIM = lunar.EX/"claims/C083.json"
START = ("keep", "guard", "ncc", "joint", "flat", "front", "color", "ncc_raw")
KEEPS = ("keepA", "keepB")
TRAIN = KEEPS + START[1:]
N = {"tt": 99156, "main": 75660, "fine": 50703, "edge_fine": 47778, "relief": 570604}
EPS = 1e-8
DETAIL = ("fine", "edge_fine")


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def request(out, cmd="reproduce"):
    return lunar.experiment(Namespace(id="E080", out=out, command=cmd))


class Registration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = lunar.verify_record(HOME)
        cls.s = lunar.read_json(HOME/"summary.json")
        cls.trials = rows(HOME/"trials.csv")
        cls.score = {(r["method"], r["scope"]): r for r in cls.trials if r["kind"] == "score"}
        cls.pair = {(r["method"], r["part"], r["scope"]): r for r in cls.trials if r["kind"] == "pair"}
        cls.pred = lunar.read_json(HOME/"predictions.json")
        cls.chain = lunar.read_json(R/"chain.json")

    def test_development_only_and_claim(self):
        task, = (t for t in lunar.read_plan()["tasks"] if t["id"] == "E080")
        self.assertEqual((task["state"], task["check"], ROOT/task["evidence"]),
                         ("verified", "reproduce", HOME/"manifest.json"))
        self.assertEqual(task["depends"], ["E073", "E076", "E077"])
        self.assertNotIn("E080", lunar.ABORT_CHECKS)
        self.assertEqual(lunar.read_json(lunar.development_protocol("E080")), {
            "id": "E080", "kind": "observation", "split": "development",
            "roles": {"development": ["POLAR-11-A_30"]}})
        self.assertEqual((self.s["scene"], self.s["split"], self.s["denominators"]),
                         ("T11_A_30", "development", N))
        self.assertEqual((len(self.meta["inputs"]), self.meta["rows"]), (97, 2213))
        c = lunar.read_json(CLAIM)
        self.assertEqual((c["id"], c["kind"]), ("C083", "observation"))
        self.assertEqual(len(c["checks"]), 25)
        self.assertEqual(len({tuple(t["path"]) for t in c["checks"]}), 25)
        for t in c["checks"]:
            self.assertEqual(t["run"], "E080")
            x = self.s
            for key in t["path"]:
                x = x[key]
            self.assertIs(type(x), type(t["value"]))
            self.assertEqual(x, t["value"])

    def test_sheet_and_penalty_accounting(self):
        counts = {"pooled": 3367, "480": 3367, "672": 3367, "directions": 1578,
                  "reach": 1278, "kernels": 144}
        for name, count in counts.items():
            sheet = rows(R/f"raw_{name}.csv")
            self.assertEqual(len(sheet), count)
            if name == "pooled":
                keep = [{k: v for k, v in r.items() if v} for r in sheet if r["scope"] in N]
                self.assertEqual(keep, [{k: v for k, v in r.items() if v} for r in self.trials])
            for r in sheet:
                if r["kind"] in ("score", "half"):
                    lunar.check_e080_penalty(r)
        self.assertEqual(Counter(r["kind"] for r in self.trials), {"score": 411, "half": 405, "pair": 1397})
        self.assertEqual(len({(r["kind"], r["method"], r["band"], r["scope"], r["part"])
                              for r in self.trials}), 2213)
        for r in self.trials:
            n = N[r["scope"]]
            self.assertEqual((r["band"], int(r["n"])), ("pooled", n))
            if r["kind"] == "pair":
                legacy = (r["method"], r["part"], r["scope"]) == ("legacy", "zero", "relief")
                cells = [416256, 0, 0, 154348] if legacy else [n, 0, 0, 0]
                self.assertEqual([int(r[k]) for k in ("both", "neither", "added", "lost")], cells)
                continue
            missed = int(r["missing"])
            self.assertEqual(int(r["answered"])+missed, n)
            self.assertEqual(int(r["fail"]), missed+int(r["gt1_answered"]))
            self.assertEqual(bool(r["complete_mae_mm"]), missed == 0)
            if r["kind"] == "score" and r["method"] not in ("legacy", "base", "zero"):
                self.assertEqual(missed, 0)
        self.assertEqual(len({a for a, k in self.score if a not in ("legacy", "base", "zero")}), 80)
        self.assertEqual(int(self.score["legacy", "tt"]["missing"]), 23496)
        self.assertEqual(int(self.pair["legacy", "zero", "relief"]["lost"]), 154348)
        self.assertEqual(sum(r["kind"] == "half" and r["complete_mae_mm"] == "" for r in self.trials), 405)
        half = next(r for r in self.trials if (r["kind"], r["method"], r["scope"]) == ("half", "guard", "tt"))
        self.assertEqual(int(half["missing"]), 2666)
        with self.assertRaisesRegex(ValueError, "penalty"):
            lunar.check_e080_penalty(dict(half, capped_mm="0"))

    def test_separate_selection_and_two_eyes(self):
        candidate = lunar.read_json(HOME/"candidates.json")
        choice = lunar.EX/"reviews/R399/selection.json"
        self.assertEqual((candidate["schema"], candidate["status"]), ("E080.candidates.v1", "cpu_verified"))
        self.assertIs(candidate["allow_after_native_check"], True)
        self.assertEqual(candidate["config"]["key"], "checked-int64-v1")
        self.assertEqual(candidate["config"]["methods"], list(START))
        for k in ("source", "photo", "camera"):
            self.assertEqual(candidate["config"][k], self.pred["config"][k])
        op = candidate["opportunities"]
        self.assertEqual((op["count"], op["raw"], op["legal"]), (128, 227526, 221211))
        self.assertEqual(sum(op["events_by_eye"]), op["events"])
        self.assertEqual(candidate["config"]["cap_scope"], "resident")
        self.assertGreater(op["events"], candidate["config"]["cap"])
        self.assertEqual(op["accounting"]["max_resident"], 5777460)
        self.assertLessEqual(op["accounting"]["max_resident"], op["accounting"]["batch_limit"])
        self.assertLessEqual(op["accounting"]["batch_limit"], candidate["config"]["cap"])
        self.assertLess(candidate["audit_resource"]["charged_s"], 1500)
        self.assertLess(max(candidate[k]["peak_bytes"] for k in ("audit_resource", "selection_resource")),
                        1950 * 2**20)
        originals = lunar.read_json(choice)["files"]
        self.assertTrue(originals.items() < candidate["files"].items())
        self.assertEqual((len(originals), len(candidate["files"]), len(self.pred["files"])), (154, 180, 1495))
        for name, file in (("selection", choice), ("candidate", HOME/"candidates.json"),
                           ("lock", HOME/"predictions.json"), ("ready", lunar.EX/"reviews/R392/ready.json")):
            self.assertEqual(lunar.digest(file), self.chain[name])
        self.assertEqual(candidate["selection"], self.chain["selection"])
        self.assertEqual(self.pred["config"]["candidate"], self.chain["candidate"])
        for role, added in zip(START, (0, 23, 4, 128, 3, 8, 18, 126), strict=True):
            arm = candidate["roles"][role]
            self.assertEqual(arm["moves"], added)
            self.assertEqual(arm["check"]["count"], 13580+added)
            self.assertIs(arm["check"]["unchanged_prefix"], True)
            self.assertEqual(arm["check"]["old_axis_outside"], {"float32": 0, "float64": 31})
            for file in ("state.npz", "cpu.npz", "trace.json"):
                self.assertEqual(candidate["files"][f"{role}/{file}"], self.pred["files"][f"cpu/{role}/{file}"])
            for name, tol in (("A", 0), ("B", 1e-7)):
                d = arm["diagnostic"][name]
                self.assertIs(d["ok"], True)
                self.assertEqual([eye["eye"] for eye in d["eyes"]], [0, 1])
                for eye in d["eyes"]:
                    self.assertIs(eye["finite"], True)
                    self.assertEqual((eye["fail"], eye["invalid"]), (0, 0))
                    self.assertLessEqual(eye["max_abs"], tol)

    def test_paired_starts_and_visibility(self):
        files = self.pred["files"]
        self.assertIs(self.pred["stopped"], False)
        self.assertEqual((self.pred["config"]["steps"], self.pred["config"]["seed"]), (30, 62))
        self.assertEqual(self.pred["mapping"], {r: r for r in TRAIN})
        self.assertEqual(self.pred["equivalent"], {r: r for r in START})
        self.assertEqual(len(self.pred["blocks"]), 8)
        self.assertEqual(self.chain["updates"], 2160)
        self.assertEqual(len({files[f"{r}/init.npz"] for r in START}), 8)
        traces, keeps = set(), set()
        for i, batch in enumerate(self.pred["blocks"]):
            order = list(TRAIN)
            random.Random(78100+i).shuffle(order)
            self.assertEqual(batch["order"], order)
            self.assertEqual(self.pred["orders"][i], order)
            for position, r in enumerate(order, 1):
                job = f"b{i}_{r}"
                base = "keep" if r in KEEPS else r
                for f in ("init", "init_native_view", "init_native_right"):
                    self.assertEqual(files[f"{job}/{f}.npz"], files[f"{base}/{f}.npz"])
                t = self.chain["runs"][job]
                stats = batch["stats"][r]
                self.assertEqual(t["position"], position)
                self.assertEqual(stats["sha"], files[f"{job}/complete.json"])
                self.assertEqual(t["count"], self.chain["initial"][base]["count"])
                self.assertEqual(stats["new_shift_mm"]["n"], t["count"])
                self.assertEqual((stats["both"], stats["half"], stats["train"], stats["old_lost"]),
                                 (t["both"], t["half"], t["fit"], t["old_lost"]))
                traces.add(files[f"{job}/trace.npz"])
                if r in KEEPS:
                    keeps.add(files[f"{job}/end.npz"])
        self.assertEqual((len(traces), len(keeps)), (72, 16))
        for role in TRAIN:
            for k in ("both", "half", "fit", "old_lost", "old_gained"):
                vals = [self.chain["runs"][f"b{i}_{role}"][k] for i in range(8)]
                self.assertEqual(self.s["ranges"][role]["visibility"][k],
                                 {"low": min(vals), "high": max(vals), "median": median(vals)})

    def test_native_endpoint_is_not_a_fresh_start(self):
        def f32(x):
            return struct.unpack("<f", struct.pack("<f", x))[0]
        fb = 625.3173359402946
        z = f32(f32(fb)*f32(1/48))
        d = f32(f32(fb)/z)
        self.assertEqual(48-d, 2**-18)
        self.assertNotEqual(z, f32(f32(fb)/48))
        for job, v in self.chain["runs"].items():
            b = v["boundary"]
            joint = job.endswith("_joint")
            self.assertEqual(b["read"]["old"], [0]*4)
            self.assertEqual(b["read"]["new"], [int(joint), 0, 0, 0])
            self.assertEqual(b["export"]["new"], [int(joint), 0, 0, 2 if joint else int(job.endswith("_ncc_raw"))])
            self.assertEqual(len(b["rows"]), int(joint))
            if joint:
                row, = b["rows"]
                self.assertEqual((row["kernel"], row["first_boundary"], row["native_d_px"]), (16902, 17, 48))
                self.assertEqual((row["z_m"], row["d_px"], row["encoded_px"]), (z, fb/z, d))

    def test_initial_reach_and_full_denominators(self):
        ks = {(r["method"], r["band"], r["scope"]): r for r in rows(R/"raw_kernels.csv")}
        self.assertEqual(len(ks), 8*3*6)
        self.assertEqual(self.pred["action"], {"actual": 20, "changed": 1341, "nonempty": True})
        native = lunar.read_json(R/"domain.json")["readouts"]["keep"]
        self.assertEqual((native["crop"]["large"], native["crop"]["add"], native["crop"]["loss"]),
                         (1341, 0, 0))
        self.assertEqual((native["pooled"]["both"], native["pooled"]["changed"]), (99200, 642))
        self.assertEqual([self.chain["initial"]["guard"][k] for k in
                          ("count", "positive_no_near", "fit", "half", "old_lost")], [23, 20, 19, 9, 0])
        for role in START:
            v = self.s["action"]["starts"][role]
            row = ks[role, "pooled", "tt"]
            self.assertEqual((int(row["added"]), int(row["touch"])), (v["added"], v["touch"]))
        self.assertEqual([int(ks["guard", "pooled", k]["touch"]) for k in N], [4, 4, 2, 2, 4])
        self.assertEqual(int(ks["guard", "pooled", "tt"]["strong"]), 0)
        rs = rows(R/"raw_reach.csv")
        self.assertEqual(len(rs), 71*3*6)
        impact = {(r["method"], r["part"], r["scope"]): r for r in rs if r["band"] == "pooled"}
        for key, r in impact.items():
            if key[2] == "outside":
                continue
            pair = self.pair[key]
            self.assertEqual(int(r["n"]), N[key[2]])
            self.assertAlmostEqual(float(r["part_gain_mm"]) + float(r["other_gain_mm"]),
                                   float(pair["gain_mm"]), delta=EPS)
        for k, counts in (("fine", [430, 266, 7, 259]), ("edge_fine", [478, 302, 190, 112]),
                          ("outside", [307, 209, 202, 7]), ("main", [695, 433, 54, 379])):
            r = impact["guard", "keep", k]
            self.assertEqual([int(r[f]) for f in ("union", "changed", "better", "worse")], counts)
            self.assertEqual(int(ks["guard", "pooled", k]["hits"]), counts[0])
        self.assertEqual(int(self.pair["guard", "keep", "edge_fine"]["edge_reversal"]), 6)
        for band, flips in (("480", 6), ("672", 0)):
            row, = (r for r in rows(R/f"raw_{band}.csv") if (r["method"], r["part"], r["scope"]) ==
                    ("guard", "keep", "edge_fine"))
            self.assertEqual(int(row["edge_reversal"]), flips)
            self.assertEqual(float(row["gain_mm"]) > 0, band == "480")
        for i in range(8):
            r = impact[f"b{i}_guard", f"b{i}_ncc", "edge_fine"]
            self.assertEqual(int(r["union"]), 478)
            self.assertGreater(float(r["part_gain_mm"]), 0)
            self.assertLess(float(self.pair[f"b{i}_guard", f"b{i}_ncc", "edge_fine"]["gain_mm"]), 0)

    def test_recompute_all_protections_and_drift(self):
        pairs = {(a, b) for a, b, k in self.pair if b != "zero"}
        self.assertEqual(len(pairs), 263)
        self.assertEqual(set(self.s["comparisons"]), {a+"_vs_"+b for a, b in pairs})
        results = {}
        for a, b in pairs:
            gains, fail = {}, set()
            for k in N:
                x, y = self.score[a, k], self.score[b, k]
                p = self.pair[a, b, k]
                full = float(y["complete_mae_mm"]) - float(x["complete_mae_mm"])
                cap = float(y["capped_mm"]) - float(x["capped_mm"])
                self.assertAlmostEqual(full, float(p["raw_shared_gain_mm"]), delta=EPS)
                self.assertAlmostEqual(cap, float(p["gain_mm"]), delta=EPS)
                if k in DETAIL:
                    gains[k] = full
                    if full <= EPS:
                        fail.add(k)
                    if k == "fine" and int(x["fine_hits"]) < int(y["fine_hits"]):
                        fail.add("fine_hits")
                elif k == "relief":
                    gains[k] = cap
                    if cap < -EPS:
                        fail.add(k)
                else:
                    gains[k+"_raw"], gains[k+"_cap"] = full, cap
                    if full < -EPS:
                        fail.add(k+"_raw")
                    if cap < -EPS:
                        fail.add(k+"_cap")
                    if int(x["gt1_answered"]) > int(y["gt1_answered"]):
                        fail.add(k+"_bad")
                    if int(p["introduced_gt1m"]) or int(p["new_gt1m"]):
                        fail.add(k+"_new")
                    if int(p["both"]) != N[k]:
                        fail.add(k+"_complete")
            expected = self.s["comparisons"][a+"_vs_"+b]
            self.assertEqual(expected["gains_mm"], gains)
            self.assertEqual(set(expected["failed"]), fail)
            self.assertIs(expected["passed"], not fail)
            results[a, b] = (not fail, gains)
        for a in ("ncc", "flat", "front"):
            ok, gain = results[a, "keep"]
            self.assertFalse(ok)
            self.assertEqual(set(gain.values()), {0.0})
            self.assertEqual(self.s["action"]["starts"][a]["touch"], 0)
        self.assertEqual(self.s["starts_against"],
                         {r: results["guard", r][0] for r in START if r != "guard"})
        self.assertIs(self.s["initial_both"], False)
        drift = {}
        for k in DETAIL:
            gaps = [abs(float(self.score[f"b{i}_keepA", k]["complete_mae_mm"]) -
                        float(self.score[f"b{i}_keepB", k]["complete_mae_mm"])) for i in range(8)]
            drift[k] = max(gaps)
            self.assertEqual(gaps, self.s["drift_mm"][k]["blocks"])
            self.assertEqual(drift[k], self.s["drift_mm"][k]["maximum"])

        def compare(role, refs, stored):
            passing, weaker = [], {k: [] for k in DETAIL}
            for i in range(8):
                outcomes = [results[f"b{i}_{role}", f"b{i}_{r}"] for r in refs]
                ok = all(v for v, _ in outcomes)
                for k in DETAIL:
                    margin = min(g[k] for _, g in outcomes)
                    weaker[k].append(margin)
                    if margin <= drift[k]+EPS:
                        ok = False
                if ok:
                    passing.append(i)
            for k in DETAIL:
                self.assertEqual(stored["gain_mm"][k]["blocks"], weaker[k])
            self.assertEqual(stored["accepted_blocks"], passing)
            self.assertIs(stored["passed"], len(passing) == 8)
            return passing

        for r in START[1:]:
            compare(r, KEEPS, self.s["vs_keeps"][r])
        for r in START[2:]:
            compare("guard", (r,), self.s["vs_opponents"][r])
        self.assertEqual(compare("guard", (*KEEPS, "ncc"), self.s["required"]), [])
        self.assertEqual(self.s["vs_opponents"]["joint"]["accepted_blocks"], list(range(8)))
        self.assertIs(self.s["terminal_all"], False)

    def test_exact_ties_and_missing_controls(self):
        # Synthetic probes of the pinned comparators, not a new scoring rule.
        x = {k: dict(n=1, answered=1, capped_mm=0, complete_mae_mm=0, gt1_answered=0,
                     fine_hits=0) for k in N}
        y = {k: dict(r) for k, r in x.items()}
        p = {k: dict(introduced_gt1m=0, new_gt1m=0) for k in N}
        for k in DETAIL:
            y[k]["complete_mae_mm"] = EPS
        x["relief"]["capped_mm"] = EPS
        self.assertEqual(archive80.verdict(x, y, p)["failed"], list(DETAIL))
        for k in DETAIL:
            y[k]["complete_mae_mm"] = nextafter(EPS, inf)
        self.assertTrue(archive80.verdict(x, y, p)["passed"])
        x["main"]["answered"] = 0
        self.assertEqual(archive80.verdict(x, y, p)["failed"], ["main_complete"])
        x["fine"].pop("complete_mae_mm")
        self.assertIn("fine", archive80.verdict(x, y, p)["failed"])
        self.assertFalse(archive80.delta_test([1+EPS, 2], 1)[1])
        self.assertTrue(archive80.delta_test([nextafter(1+EPS, inf), 2], 1)[1])
        self.assertFalse(archive80.delta_test([None, 2], 1)[1])
        self.assertFalse(archive80.delta_test([2, 2], None)[1])

    def test_false_missing_costs(self):
        # Three false zeros preserve the pooled equality but violate the minimum cost.
        stress = [r for band in ("pooled", "480", "672") for r in rows(R/f"raw_{band}.csv")
                  if (r["kind"], r["method"], r["scope"]) == ("half", "guard", "tt")]
        self.assertEqual([int(r["missing"]) for r in stress], [2666, 121, 2545])
        self.assertEqual(sum(int(r["n"]) for r in stress[1:]), int(stress[0]["n"]))
        for r in stress:
            with self.assertRaisesRegex(ValueError, "penalty"):
                lunar.check_e080_penalty(dict(r, capped_mm="0"))

    def test_penalty_bounds_and_absent_means(self):
        empty = dict(n=0, answered=0, missing=0, gt1_answered=0, fail=0)
        absent = dict(empty, n=2, missing=2, fail=2, capped_mm=1000)
        partial = dict(absent, answered=1, missing=1, fail=1, conditional_mae_mm=40, capped_mm=520)
        complete = dict(empty, n=1, answered=1, conditional_mae_mm=1000,
                        complete_mae_mm=1000, capped_mm=1000)
        # Answered errors 1160, 40 and 0 mm, plus one missing response.
        clipped = dict(n=4, answered=3, missing=1, gt1_answered=1, fail=2,
                       conditional_mae_mm=400, capped_mm=510)
        for row in (empty, absent, partial, complete, clipped, dict(clipped, capped_mm=500)):
            lunar.check_e080_penalty(row)
        for row in (dict(empty, capped_mm=0), dict(absent, capped_mm=0),
                    dict(absent, conditional_mae_mm=0), dict(partial, capped_mm=510),
                    dict(partial, complete_mae_mm=40), dict(partial, answered=2),
                    dict(partial, gt1_answered=2, fail=3), dict(clipped, fail=1),
                    dict(clipped, capped_mm=499), dict(clipped, capped_mm=551),
                    dict(clipped, conditional_mae_mm=2000, capped_mm=1001),
                    dict(complete, complete_mae_mm=""), dict(complete, complete_mae_mm=999),
                    dict(complete, capped_mm="nan"), dict(clipped, conditional_mae_mm="inf")):
            with self.subTest(row=row), self.assertRaises(ValueError):
                lunar.check_e080_penalty(row)

    def test_penalty_rejected_before_dispatch(self):
        # Replace parsed values only. All source and output hashes still pass.
        tables = {}
        combined = []
        for band in ("pooled", "480", "672", "directions"):
            path = R/f"raw_{band}.csv"
            tables[path] = rows(path)
            combined.extend(archive80.parse(path.read_bytes()))
        tables[HOME/"trials.csv"] = self.trials

        def is_target(r):
            return (r["kind"], r["method"], r["scope"]) == ("half", "guard", "tt")

        changed = [dict(r, capped_mm=0) if is_target(r) else r for r in combined]
        self.assertEqual(sum(map(is_target, changed)), 3)
        archive80.validate(changed)  # Frozen standalone validator only.
        reader = csv.DictReader
        three = {R/f"raw_{band}.csv" for band in ("pooled", "480", "672")}
        for affected in (three, *({p} for p in sorted(three | {HOME/"trials.csv"}))):
            def fake(stream, *args, **kwargs):
                path = Path(stream.name)
                if path in affected:
                    return (dict(r, capped_mm="0") if is_target(r) else r for r in tables[path])
                return reader(stream, *args, **kwargs)

            with (self.subTest(files=affected), patch.object(csv, "DictReader", fake),
                  patch.object(lunar.subprocess, "run") as run):
                with self.assertRaisesRegex(ValueError, "E080: .*penalty bounds"):
                    request("local/unused")
                run.assert_not_called()

    def test_public_replay_only(self):
        local = ROOT/"local"
        with TemporaryDirectory(dir=local) as folder:
            out = Path(folder)/"public"
            self.assertEqual(request(out), 0)
            self.assertEqual({p.name for p in out.iterdir()}, {"trials.csv", "summary.json"})
            for name in self.meta["outputs"]:
                self.assertEqual((out/name).read_bytes(), (HOME/name).read_bytes())
            with self.assertRaisesRegex(ValueError, "fresh directory"):
                request(out)
            for altered in self.meta["outputs"]:
                dest = Path(folder)/altered

                def corrupt(*args, **kw):
                    dest.mkdir()
                    for name in self.meta["outputs"]:
                        (dest/name).write_bytes((HOME/name).read_bytes() + (b"\n" if name == altered else b""))

                with patch.object(lunar.subprocess, "run", corrupt), self.assertRaisesRegex(ValueError, "mismatch"):
                    request(dest)

    def test_denied_before_replay(self):
        original = Path.read_bytes
        with patch.object(lunar.subprocess, "run") as run:
            for out, cmd in (("local/unused", "run"), (None, "reproduce"), ("local/../records", "reproduce"),
                             ("local/worktrees/no", "reproduce"), ("local/observations/no", "reproduce")):
                with self.assertRaises(ValueError):
                    request(out, cmd)
            for bad in (CLAIM, HOME/"manifest.json", HOME/"predictions.json", HOME/"candidates.json",
                        HOME/"trials.csv", HOME/"summary.json", R/"chain.json", R/"RULING.md",
                        R/"raw_pooled.csv", R/"raw_reach.csv", R/"raw_kernels.csv",
                        lunar.EX/"protocols/E080.json", lunar.EX/"protocols/E080_完整新增复核.md",
                        ROOT/"05_算法代码/ellipsoid_gs/archive80.py", ROOT/"05_算法代码/ellipsoid_gs/archive76.py"):
                def corrupt(path):
                    return original(path) + (b"\n" if path == bad else b"")
                with (self.subTest(file=bad.name), patch.object(Path, "read_bytes", corrupt),
                      self.assertRaisesRegex(ValueError, "E080: .*changed")):
                    request("local/unused")
            is_file = Path.is_file
            with (patch.object(Path, "is_file", lambda p: p != CLAIM and is_file(p)),
                  self.assertRaisesRegex(ValueError, "E080: missing")):
                request("local/unused")
            run.assert_not_called()


if __name__ == "__main__":
    main(verbosity=2)
