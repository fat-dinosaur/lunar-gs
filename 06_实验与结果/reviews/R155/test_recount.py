"""R155 boundary tests and independent arithmetic cross-checks."""
import math
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as rc


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = rc.load()
        cls.maxima, cls.ranks, cls.q = rc.calibrate(cls.groups)

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            rc.keys([dict(group="0", slot="0")] * 2)

    def test_tied_calibration(self):
        g = {i: [{"scores": dict.fromkeys(rc.RULE, int(i < 2))}] for i in rc.CAL}
        self.assertEqual(rc.calibrate(g)[2][rc.REF], 1)

    def test_boundaries(self):
        r = next(x for x in self.groups[160] if x["w"] == "D10")
        for z, correct in [(0.05, True), (0.15, True), (math.nextafter(.05, 0), False),
                           (1.5 * .1, False), (-.1, False)]:
            x = dict(r, raw={"native": z}, scores={rc.PRIMARY: 1})
            self.assertFalse(rc.vote(x, rc.PRIMARY, 1)["use"])
            self.assertEqual(rc.vote(x, rc.PRIMARY, math.nextafter(1, 0))["ok"], correct)
        self.assertEqual(rc.limits(Decimal(".2")), (.1, .3))

    def test_independent_mixture(self):
        diff = []
        for g in rc.EVAL:
            hit = 0
            for x in self.groups[g]:
                if x["w"] in ("D10", "D20"):
                    d = int(x["w"][1:])
                    z = x["raw"]["native"]
                    hit += (x["scores"][rc.PRIMARY] > self.q[rc.PRIMARY] and d/200 <= z <= 3*d/200)
            diff.append(hit)
        self.assertGreater(self.q[rc.REF], .30)
        self.assertEqual(sum(diff), 1372)
        self.assertEqual(rc.lower(diff), 604144)
        for t in [0, 100000, 604144, 604145]:
            m = F(t, 10**6)
            result = sum(math.prod((1-a) + a*(1+F(x, 16))/(1+m) for x in diff)
                         for a in map(F, ["1/8", "1/4", "1/2", "3/4", "1"]))/5
            self.assertEqual(result, rc.evalue(diff, t))
            self.assertEqual(t <= 604144, result >= 40)

    def test_extremes_and_guard(self):
        self.assertEqual(rc.lower([-16]*128), -rc.GRID)
        self.assertFalse(rc.paired([0]*128)["sign_pass"])
        self.assertEqual(rc.paired([1]*6 + [0]*122)["sign_exact"], "1/64")
        for d, k, e, expected in [(204, 6, 0, False), (205, 6, 0, True),
                                  (205, 7, 0, False), (205, 0, 1, False)]:
            self.assertEqual(rc.decision([16]*12 + [d-192] + [0]*115, 1600, k, e)["pass_main"],
                             expected)

    def test_partition(self):
        for m in rc.RULE:
            for g in rc.EVAL:
                rows = [rc.vote(x, m, self.q[m]) for x in self.groups[g] if x["primary"]]
                v = rc.metrics(rows)
                self.assertEqual(v["hit"] + v["over"] + v["below"], 16)
                self.assertEqual(v["groups"], 1)

    def test_status(self):
        for rows in self.groups.values():
            for x in rows:
                pred = x["pred"]
                self.assertEqual(pred["winner"] == "1", pred["status"] == "stationary")
                self.assertEqual(pred["converged"] == "1", all(
                    pred[b] in ("stationary", "roundoff") for b in ("flat0", "flat", "pos", "neg")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
