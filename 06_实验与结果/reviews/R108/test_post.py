"""Hand-built E025 votes, including cutoffs, tied arms and inactive groups."""
import os
from pathlib import Path
import sys
import unittest

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import post as p


class Ballots(unittest.TestCase):
    def setUp(self):
        self.data = {}
        for i in range(64):
            for f in ("smooth", "crater", "rim", "rough"):
                for r in ("nominal", "middle", "stress"):
                    self.data[i, f, r] = dict(group=i, family=f, regime=r, methods={
                        m: dict(act=False, good=False, worse=False, gap=False)
                        for m in ("guard", "tent", "calibrated", "control", "paired")})

    def mark(self, i, f, r, m, flag="good"):
        cell = self.data[i, f, r]["methods"][m]
        cell["act"] = cell[flag] = True

    def result(self):
        return p.ballots(list(self.data.values()))[1]

    def test_risk(self):
        self.mark(5, "rim", "stress", "paired", "gap")
        self.mark(5, "smooth", "middle", "guard", "worse")
        risk = self.result()["H1"]
        self.assertEqual(risk["activated"], 0)
        self.assertAlmostEqual(risk["upper"], 1-.05**(1/64))
        self.assertTrue(risk["passed"])
        self.mark(4, "rough", "stress", "tent", "gap")
        self.mark(4, "crater", "stress", "guard", "worse")
        risk = self.result()["H1"]
        self.assertEqual(risk["fail"], 1)
        self.assertFalse(risk["passed"])

    def test_hard_pair(self):
        for i in range(32):
            self.mark(i, "rim", "middle", "calibrated")
            self.mark(i, "crater", "nominal", "calibrated")
            self.mark(i, "smooth", "stress", "calibrated")
            if i < 31:
                self.mark(i, "rim", "stress", "calibrated")
        for i in range(1, 25):
            self.mark(i, "rough", "middle", "control")
            self.mark(i, "crater", "middle", "control")
        first = self.result()
        self.assertEqual(first["H2"], dict(calibrated=31, passed=False))
        self.assertEqual(first["H3"]["net"], 7)
        self.assertFalse(first["H3"]["passed"])
        self.mark(31, "rim", "stress", "calibrated")
        changed = self.result()
        self.assertTrue(changed["H2"]["passed"])
        self.assertTrue(changed["H3"]["passed"])
        self.assertEqual(changed["H3"]["wins"], 8)

    def test_stress_difference(self):
        for i in range(9):
            self.mark(i, "smooth", "stress", "calibrated")
        self.mark(0, "rough", "stress", "calibrated")
        self.mark(9, "rim", "stress", "guard")
        self.assertEqual(self.result()["H4"], dict(calibrated=9, guard=1, only_flat=8,
                                                   wins=9, losses=1, net=8, passed=True))
        self.mark(2, "rough", "stress", "guard")
        self.assertFalse(self.result()["H4"]["passed"])


if __name__ == "__main__":
    unittest.main()
