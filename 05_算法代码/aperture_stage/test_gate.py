"""Invented gate evidence, never obtained from a previous benchmark."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_gate as g


def artificial_report(*, ten=True):
    arms = {}
    for i, (arm, engine) in enumerate((("old", "eimmart_pair"), ("new", "aperture_pair"))):
        groups = {}
        for j, label in enumerate(("a", "b")):
            q = 4+j if i else 0
            groups[label] = dict(n=5, qualified=q, qualified10=q, rejected=0, dangerous=0,
                                 extension_losses=0, prediction_sha256=g.arm_digest([arm, label]),
                                 summary_sha256=g.arm_digest([arm, label, "scores"]))
        row = dict(schema=g.SCHEMA, split="test", arm=arm, engine=engine, n=10,
                   prediction_sha256=g.arm_digest([arm]), groups=groups, rejected=0,
                   qualified=9*i, qualified10=9*i, dangerous=0, extension_losses=0)
        arms[arm] = dict(row, summary_sha256=g.arm_digest(row))
    domains = {k: dict(strict=9, equal=1, decreased=0, new_by_group=dict(a=4, b=5),
                       new_total=9, paired_pass=True, quota_pass=True) for k in ("common6", "common")}
    if not ten:
        new = arms["new"]
        new.update(qualified10=8, extension_losses=1)
        new["groups"]["a"].update(qualified10=3, extension_losses=1)
        new["summary_sha256"] = g.arm_digest({k: v for k, v in new.items() if k != "summary_sha256"})
        domains["common"].update(new_by_group=dict(a=3, b=5), new_total=8, quota_pass=False)
    return dict(schema=g.SCHEMA, split="test", prediction_sha256="1"*64, n=10, dangerous=0,
                qualified=9, qualified10=arms["new"]["qualified10"], proceed=True, paired_pass=True,
                paired_pass10=True, extension_pass=ten, extension_losses=int(not ten),
                primary="common6", diagnostic=False,
                identities=dict(both_chosen=10, chosen_equal=10, status_equal=10, sparse_equal=0),
                domains=domains, arms=arms, artifacts=dict(pairs="2"*64, matched="3"*64))


class Gate(unittest.TestCase):
    def test_thresholds(self):
        report = artificial_report()
        g.verify(report, "1"*64)
        for change in (dict(schema="E020.double-right.synthetic.1"), dict(n=5), dict(n=10.0),
                       dict(dangerous=1), dict(dangerous=False), dict(split="dev"), dict(split="legacy"),
                       dict(qualified=8), dict(qualified10=8), dict(qualified10=10),
                       dict(proceed=False), dict(paired_pass=False), dict(extension_pass=False),
                       dict(proceed=1), dict(prediction_sha256="2"*64)):
            with self.subTest(change=change):
                self.assertRaises(ValueError, g.verify, dict(report, **change), "1"*64)


    def test_six_only(self):
        for report in (artificial_report(ten=False), artificial_report()):
            if report["qualified10"] == 9:
                report.update(paired_pass10=False, extension_pass=False)
                report["domains"]["common"].update(paired_pass=False, strict=9, decreased=1, equal=0)
            self.assertEqual(g.verify(report, "1"*64), {"common6": True, "common": False})
            report["extension_pass"] = True
            self.assertRaises(ValueError, g.verify, report, "1"*64)

    def test_nested_evidence(self):
        for path, replacement in (
                ("identities.chosen_equal", 9), ("identities.both_chosen", 9),
                ("identities.status_equal", 9), ("arms.old.groups.a.dangerous", 1),
                ("arms.old.engine", "aperture_pair"), ("arms.new.groups.b.n", 4),
                ("arms.new.groups.a.qualified", 3), ("arms.new.groups.a.prediction_sha256", "0"*64),
                ("arms.old.groups.a.summary_sha256", None), ("arms.new.summary_sha256", "a"*64),
                ("domains.common.strict", 8), ("domains.common6.decreased", 1),
                ("domains.common6.new_by_group.a", 3), ("domains.common.quota_pass", False),
                ("domains.common6.paired_pass", 1), ("domains.common6.equal", 2),
                ("artifacts.pairs", "bad"), ("diagnostic", True), ("primary", "common")):
            report = artificial_report()
            names = path.split(".")
            row = report
            for name in names[:-1]:
                row = row[name]
            row[names[-1]] = replacement
            with self.subTest(path=path):
                self.assertRaises(ValueError, g.verify, report, "1"*64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
