"""Independent follow-up controls on the e02a3d4 crossing record and analytic identity."""
import json
from unittest import TestCase
from compare import read
from noisy import S, RAW, HERE, root, F


class CheckAdditional(TestCase):
    def test_crossing_shift(self):
        anchors, _ = read("anchors")
        controls = 0
        for key, row in anchors.items():
            for k, anchor in enumerate(row["anchors"][1:-1]):
                e, *knots = [v*(S//RAW) for v in anchor]
                for delta in (-1, 1):
                    with self.assertRaisesRegex(ArithmeticError, "root box"):
                        root(knots, e+delta*(S//10**10), int(key.endswith("edge")), k, True)
                    controls += 1
        self.assertEqual(controls, 16)

    def test_three_drops(self):
        reports = json.loads((HERE/"comparison.json").read_bytes())["evidence"]
        rows = [event for group in reports.values() for event in group["events"]]
        self.assertEqual(len(rows), 8)
        for item in rows:
            triples = [item[k] for k in ("drop", "closing_product", "release_product")]
            self.assertLessEqual(max(F(z[0]) for z in triples), min(F(z[1]) for z in triples))
            self.assertGreater(min(F(z[0]) for z in triples), F("0.1306"))
