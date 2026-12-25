"""Synthetic boundary checks, including refusal and outward rounding."""
import unittest
import numpy as np
from guard import BUDGETS, N, Q, Budget, guarded, intervals, outer_sets
from worlds import exact_scene


class BudgetTests(unittest.TestCase):
    def setUp(self):
        codes = np.array(exact_scene("shift")["codes"], dtype=np.int32)
        self.c = np.repeat(codes[:, None, :], N, axis=1)
        self.z = np.zeros((N, N))
        self.p = self.z+2

    def test_authorization(self):
        b = BUDGETS["joint"]
        self.assertTrue(np.array_equal(guarded(self.c, self.z, self.p, b), self.z))
        with self.assertRaises(TypeError):
            guarded(self.c, self.z, self.p, b, verified_contract=1)
        y = guarded(self.c, self.z, self.p, b, verified_contract=True)
        self.assertEqual(float(y[16, 16]), 3/4)
        self.assertTrue((y <= 55/64).all())

    def test_contradiction(self):
        c = self.c.copy()
        c[:, :, ::2], c[:, :, 1::2] = 0, Q
        b = BUDGETS["joint"]
        self.assertIsNone(intervals(c, b))
        self.assertTrue(np.array_equal(guarded(c, self.z, self.p, b, verified_contract=True), self.z))

    def test_validation(self):
        for b in ({"light": -1}, {"tv128": 129}, {"shift128": 9.0}, {"tv128": True}):
            with self.assertRaises(ValueError):
                Budget(**b)
        for c in (self.c.astype(np.uint32), self.c[:, :, :2], self.c+1):
            with self.assertRaises(ValueError):
                intervals(c, BUDGETS["base"])

    def test_nesting_and_wide_budget(self):
        lo, hi = intervals(self.c, BUDGETS["joint"])
        for variant in BUDGETS.values():
            x, y = intervals(self.c, variant)
            self.assertTrue(((lo <= x) & (y <= hi)).all())
        full, (x, y) = outer_sets(self.c, Budget(128, 128, Q))
        self.assertTrue(((x == 0) & (y == Q)).all())
        a, b = full.envelope_m()
        self.assertTrue(((a == -4) & (b == 4)).all())


if __name__ == "__main__":
    unittest.main()
