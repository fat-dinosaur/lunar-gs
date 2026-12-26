"""R121 finite checks of arithmetic, failure modes, and displayed enclosures."""
from fractions import Fraction as F
from pathlib import Path
import csv
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as v  # noqa: E402


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((v.DIR/"cert.json").read_text(encoding="utf8"))
        cls.table = list(csv.DictReader((v.DIR/"results.csv").read_text().splitlines()))

    def test_sin_fold(self):
        for n in range(16):
            for d, value in [(0, 0), (1, v.Q//2), (3, v.Q), (5, v.Q//2)]:
                angle = (6*n+d)*v.P//6
                self.assertLessEqual(abs(v.sin_scaled(angle)-(-1)**n*value), v.ERR)
        self.assertEqual(v.sin_scaled(16*v.P), 0)
        with self.assertRaises(ValueError):
            v.sin_scaled(16*v.P+1)

    def test_missing_case(self):
        with self.assertRaises(ValueError):
            v.verify({**self.data, "rows": self.data["rows"][:-1]})
        with self.assertRaises(ValueError):
            v.enclose({**self.data["rows"][0], "C": 3})
        with self.assertRaises(ValueError):
            v.enclose({**self.data["rows"][0], "p": [1]*97})

    def test_zero_noise_correction(self):
        row = self.data["rows"][0]
        lo, hi, cap, gap, corr, _, _ = v.enclose(row)
        self.assertGreater(corr, 0)
        self.assertGreater(gap, 0)
        self.assertGreater(cap, 1)
        self.assertLess(lo, hi)
        # Deleting all dual weights must produce a large paid residual.
        no_dual = {**row, "samples": [0]*8, "grid": []}
        self.assertGreater(v.enclose(no_dual)[-1], 100)
        # A sine with large nonzero samples fails as a positive lower bound.
        with self.assertRaises(ValueError):
            v.enclose({**row, "p": [v.S]+[0]*95})

    def test_sine_interpeak(self):
        # Odd grid count misses the peak of sin(theta) at pi/2.
        cap, gap = v.peak([v.S], 9)
        self.assertGreater(cap, 1)
        self.assertLess(cap-1, gap)

    def test_group_contrasts(self):
        self.assertEqual(len(self.table), 12)
        widths, gaps = [], []
        for row in self.table:
            width = F(row["upper"])-F(row["lower"])
            self.assertEqual(width, F(row["width"]))
            widths.append(width)
            a, b = F(row["diff_lo"]), F(row["diff_hi"])
            self.assertGreater(a*b, 0)
            self.assertEqual(a > 0, row["tau"] == "0.5")
            gaps.append((min(abs(a), abs(b)), max(abs(a), abs(b))))
        self.assertEqual(max(widths), F("0.0074013"))
        self.assertEqual(widths.index(max(widths)), 2)
        self.assertGreater(gaps[4][0], max(b for i, (_, b) in enumerate(gaps) if i != 4))
        for i in (0, 1, 4, 5, 8, 9):
            self.assertLess(gaps[i+2][1], gaps[i][0])

    def test_signed_rounding(self):
        self.assertEqual(v.fmt(-F(1, 3), False), "-0.3333334")
        self.assertEqual(v.fmt(-F(1, 3)), "-0.3333333")
        self.assertEqual(v.fmt(F(1, 2)), "0.5000000")


if __name__ == "__main__":
    unittest.main()
