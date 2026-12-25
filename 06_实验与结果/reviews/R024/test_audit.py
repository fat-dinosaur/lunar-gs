"""Single-threaded checks. Never invoke an author module."""
import math
import unittest

from locked import HERE, SHAPE, MID, STEP, np, joined, json, asjson, domains
from first import gate, box_margin, first
from measure import X, Y, orientation, run
from disc import R, edge_summary, kernel, value, margin
from beam_check import evaluate
from tails import diagnostics, incident
from compare import compare, read


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.pin = joined()

    def same(self, entries):
        for name, data in entries.items():
            self.assertEqual((HERE/name).read_bytes(), data, name)

    def test_locked_order(self):
        self.assertEqual([k for k, *_ in self.cases], list("12345"))
        self.same({"first.json": asjson(first(self.cases, self.pin))})

    def test_thresholds(self):
        self.assertEqual(gate("ok", True, -20, 1, 13313, True, True), (True, False))
        self.assertEqual(gate("ok", True, 0, 0, 13312, True, True), (False, False))
        self.assertEqual(gate("ok", True, 40, -4, 16000, True, True), (False, False))
        self.assertEqual(gate("failed", True, 40.01, 0, 0, False, False), (False, True))
        self.assertEqual(gate("failed", True, 0, -4.01, 0, False, False), (False, True))
        self.assertEqual(gate("ok", True, 2, 0, 16000, False, True), (False, False))
        self.assertEqual(gate("ok", True, 2, 0, 16000, True, False), (False, False))
        self.assertEqual(gate("failed", False, None, None, 0, False, False), (False, False))

    def test_forged_mask(self):
        _, r, m, _, _, _ = self.cases[0]
        wrong = dict(m, common=m["common"].copy())
        wrong["common"][MID, MID] = False
        with self.assertRaises(ValueError):
            domains(wrong, r["result"]["counts"])

    def test_orientation(self):
        zero = X*0
        slope = np.zeros((2, *SHAPE, 2))
        slope[0, :, :, 0] = 1.
        self.assertTrue(orientation(zero, zero, slope)[0].all())
        test = np.where(X >= 0, -2*STEP, 0.)
        ok, bad = orientation(test, zero, slope)
        self.assertEqual(bad, SHAPE[0]-1)
        self.assertFalse(ok[:, MID-1:MID+1].any())

    def test_disc_exact(self):
        # Affine reproduction, and a kink exactly along the NW-SE diagonal.
        for x, y in ((0., 0.), (-.405, .79), (66.93, -73.7), (-42., -13.)):
            w = kernel(x, y)
            self.assertAlmostEqual(value(2*X-3*Y+4, w), 2*x-3*y+4, places=10)
        self.assertAlmostEqual(value(abs(X-Y), kernel(0, 0)), 4*math.sqrt(2)*R/(3*math.pi), places=12)

    def test_disc_contact(self):
        mask = np.ones(SHAPE, bool)
        self.assertGreater(box_margin(mask, 73.71), 0)
        mask[MID, MID+4] = False
        x = 3*STEP-R
        self.assertAlmostEqual(margin(mask, x, 0), 0., places=12)
        self.assertLess(margin(mask, x+.01, 0), 0)
        self.assertGreater(margin(mask, x-.01, 0), 0)
        self.assertLess(box_margin(mask, 73.71), 0)

    def test_denominator(self):
        edges = [{"inv_weight": 2, "err_m": -1.}, {"inv_weight": 6, "err_m": 5.}]
        self.assertAlmostEqual(edge_summary(edges), 2.)
        self.assertIsNone(edge_summary([]))
        self.assertIsNone(edge_summary(edges+[{"inv_weight": 1, "err_m": None}]))

    def test_no_complete_cell(self):
        mask = np.zeros(SHAPE, bool)
        mask[1, 1] = mask[1, 2] = mask[2, 2] = True
        self.assertEqual(incident(mask).sum(), 0)
        mask[2, 1] = True
        self.assertEqual(incident(mask).sum(), 4)

    def test_masks_and_long_tail(self):
        self.same(run(self.cases, self.pin))
        self.same(diagnostics(self.cases))
        tail = read(HERE/"tails.csv", "case domain method")
        self.assertEqual(tail["2","common","gs"]["above_40_no_quad"], "3")
        rows = read(HERE/"sectors.csv", "case sector")
        for k, _, _, masks, _, _ in self.cases:
            g = [v for (key, _), v in rows.items() if k == key]
            self.assertEqual(sum(int(v["missing"]) for v in g), (~masks["common"]).sum())

    def test_conditional_pairs(self):
        self.same(evaluate(self.cases))
        r = json.loads((HERE/"comparison.json").read_bytes())
        self.assertFalse(r["independent_original_xy"])
        self.assertEqual(r["unlocated_edge_rows"], 24)
        self.assertLess(max(r["max_abs_forecast_spot_delta_m"].values()), 1.e-7)

    def test_released_summary(self):
        self.same(compare())


if __name__ == "__main__":
    unittest.main(verbosity=2)
