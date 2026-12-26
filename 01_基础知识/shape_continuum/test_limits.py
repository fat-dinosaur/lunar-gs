"""Analytic boundaries, no E016 samples."""
import unittest
from develop import (FAMILIES, SUPPLEMENT, np, T, check, estimate, peak_bytes, warm, sys)
from shape_evidence.support import X, Y

FAMILIES = (*FAMILIES, *SUPPLEMENT)
Z = (X-2*Y+16)/64
D = np.maximum(abs(X-16), abs(Y-16))


class Limits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warm()

    def test_no_image(self):
        lo, hi = np.full_like(Z, -4), np.full_like(Z, 4)
        records = {m: estimate(Z, lo, hi, family=m) for m in FAMILIES}
        for r in records.values():
            self.assertTrue(np.array_equal(r.height_m, Z))
            self.assertEqual(r.guaranteed_fraction, 0)
            self.assertEqual(len(r.support.branches), 50)
        check(*(np.int64(t*T) for t in (Z, lo, hi)), records)
        for m in FAMILIES:
            known = estimate(Z, Z, hi, family=m)
            self.assertTrue(np.array_equal(known.height_m, Z))
            # The negative branch contains the zero field even in a one-sided box.
            self.assertEqual(known.signs, (-1, 1))
            self.assertEqual(max(cap for (s, _), cap in known.support.branches.items() if s < 0), 0)

    def test_step(self):
        t = Z+np.where((X-16)**2+(Y-16)**2 <= 4, .5, 0)
        for family in FAMILIES:
            with self.assertRaisesRegex(ValueError, "no compatible"):
                estimate(Z, t, t, family=family)

    def test_model_error(self):
        # A true off-center protrusion obeys patch but violates the assumed outward rise cap.
        f = (D < 13).astype(np.int64)+np.maximum(0, 42-14*(abs(X-22)+abs(Y-16)))
        actual = Z+f/64
        lo, hi = Z.copy(), Z+1
        lo[16, 22] += 43/64
        self.assertTrue(((lo <= actual) & (actual <= hi)).all())
        patch = estimate(Z, actual, actual, family="patch")
        self.assertTrue(np.array_equal(patch.height_m, actual))
        recs = {m: estimate(Z, lo, hi, family=m) for m in FAMILIES}
        check(*(np.int64(t*T) for t in (Z, lo, hi)), recs)
        for m, rec in recs.items():
            damage = 64*(abs(rec.height_m-actual)-abs(actual-Z))
            print(m, "spike damage at (19,16) ticks", damage[16, 19], "worse cells", (damage > 0).sum())
            if m == "patch":
                self.assertTrue((damage <= 0).all())
            else:
                self.assertGreaterEqual(damage[16, 19], 12)

    def test_fractional(self):
        # Not a multiple of the generator grid. Repeat both signs with nonzero-width boxes.
        f = np.minimum(12*(13-np.minimum(D, 13))/64, 25/64+1/T)
        for sign in (-1, 1):
            t = Z+sign*f
            for lo, hi in ((t, t), (t-0.0625, t+0.03125)):
                out = {m: estimate(Z, lo, hi, family=m) for m in FAMILIES}
                check(*(np.int64(a*T) for a in (Z, lo, hi)), out)
                for r in out.values():
                    self.assertTrue((abs(r.height_m-t) <= abs(Z-t)).all())
                    if lo is hi:
                        self.assertTrue(np.array_equal(t, r.height_m))
        self.assertNotIn("torch", sys.modules)
        self.assertLessEqual(peak_bytes(), 800_000_000)


if __name__ == "__main__":
    unittest.main()
