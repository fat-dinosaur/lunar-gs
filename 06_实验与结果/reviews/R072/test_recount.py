"""Artificial rejection probes. Never run these within the custodian process."""
from fractions import Fraction as Q
import json
import unittest

from . import recount
from .exercise import prepare
from .meter import decision, recount_costs
from .public import compact, sha
from .readback import read_records, read_rows
from .reconcile import verify


def repack(files, name, body):
    manifest = json.loads(files["audit.json"])
    manifest["files"][name] = dict(bytes=len(body), sha256=sha(body))
    return files | {name: body, "audit.json": compact(manifest) + b"\n"}


class Boundary(unittest.TestCase):
    def test_exact(self):
        half = [Q(1, 2)] * 13
        tie = [Q(1, 100)] * 13
        self.assertFalse(decision(tie, half)["passes"])
        high = [x + Q(1, 10**30) for x in tie]
        self.assertTrue(decision(high, half)["passes"])
        self.assertTrue(decision([-x for x in high], half)["reverse_passes"])
        self.assertFalse(decision(high, [Q(0)] + [Q(1)]*12)["passes"])
        self.assertFalse(decision(high, [Q(1, 2) - Q(1, 10**30)]*13)["passes"])
        one = decision([Q(1), *([Q()]*12)], half)
        self.assertEqual(one["leave_one_min_m"], Q())
        self.assertFalse(one["passes"])


class Tamper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.records, cls.files = prepare("full")
        spots, cls.allow, meta = read_rows(cls.rows)
        refs, why = read_records(cls.records, cls.allow)
        cls.args = meta, why, *recount_costs(spots, refs)
        verify(*cls.args, cls.files)

    def test_bad_receipt(self):
        r = self.rows[0]
        e = r["same_edges"][0]
        for bad in (dict(key_a=e["key_b"], key_b=e["key_a"]), dict(inv_weight=e["inv_weight"]+1)):
            changed = r | dict(same_edges=[e | bad, *r["same_edges"][1:]])
            with self.assertRaisesRegex(ValueError, "^R072 rejected receipts$"):
                recount([changed, *self.rows[1:]], self.records, self.files)
        with self.assertRaises(ValueError):
            recount(self.rows[::-1], self.records, self.files)
        s = r["spots"][0]
        changed = r | dict(spots=[s | dict(spot=0), *r["spots"][1:]])
        with self.assertRaises(ValueError):
            read_rows([changed, *self.rows[1:]])

    def test_bad_records(self):
        for change in (dict(relative_mm=True), dict(relative_mm=1), dict(relative_mm=0.),
                       dict(reason="prediction_missing"), dict(private=1)):
            with self.assertRaises(ValueError):
                read_records([self.records[0] | change, *self.records[1:]], self.allow)
        for seq in (self.records[:-1], self.records[::-1],
                    [self.records[0], self.records[1] | dict(relative_mm=2**31-1), *self.records[2:]]):
            with self.assertRaises(ValueError):
                read_records(seq, self.allow)
        key = self.records[0]["local_id"]
        with self.assertRaises(ValueError):
            read_records(self.records, self.allow | {key: False})
        mapping = {r["local_id"]: r["relative_mm"] for r in self.records}
        self.assertEqual(read_records(mapping, self.allow), read_records(self.records, self.allow))
        missing = mapping | {self.records[-1]["local_id"]: None}
        self.assertEqual(read_records(missing, self.allow)[1]["unspecified_missing"], 1)

    def test_opaque_failure(self):
        data = [self.records[0] | dict(relative_mm=654321), *self.records[1:]]
        try:
            recount(self.rows, data, self.files)
        except ValueError as exc:
            self.assertEqual(str(exc), "R072 rejected records")
            self.assertIsNone(exc.__context__)
            frame = exc.__traceback__.tb_next.tb_frame
            self.assertEqual({k for k, value in frame.f_locals.items() if value is not None}, {"stage"})
        else:
            self.fail("bad origin accepted")

    def test_consistently_rehashed(self):
        for field in ("service", "support", "orbit", "joint", "reverse", "fp", "direction"):
            summary = json.loads(self.files["summary.json"])
            group = summary["groups"]["same_disc"]["common6"]
            score = group["pairs"]["prior_vs_gs"]["5"]
            if field == "service":
                group["methods"]["prior"]["service5"] += .001
            elif field == "support":
                group["predicted"] -= 1
            elif field == "orbit":
                score["exact"]["leave_one_m"][3] = "0"
            elif field == "joint":
                summary["traditional"]["all_pass"] = True
            elif field == "reverse":
                summary["conclusions"]["primary_reverse"] = True
            elif field == "fp":
                score["binary64"]["decision_differs"] = True
            else:
                summary["traditional"]["directions"]["traditional_vs_p_gs"] = "forward"
            files = repack(self.files, "summary.json", compact(summary) + b"\n")
            with self.assertRaises(ValueError):
                verify(*self.args, files)
        for name in ("contrasts.csv", "strata.csv", "report.md"):
            bad = self.files[name].replace(b"prior", b"stereo", 1)
            self.assertNotEqual(bad, self.files[name])
            with self.assertRaises(ValueError):
                verify(*self.args, repack(self.files, name, bad))
        with self.assertRaises(ValueError):
            verify(*self.args, self.files | {"channel.json": b"{}"})

    def test_stale_reading(self):
        changed = [self.records[0], self.records[1] | dict(relative_mm=-31231), *self.records[2:]]
        with self.assertRaisesRegex(ValueError, "^R072 rejected report$"):
            recount(self.rows, changed, self.files)


if __name__ == "__main__":
    unittest.main(verbosity=2)
