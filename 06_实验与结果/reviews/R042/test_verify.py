"""Synthetic in-memory checks of the R042 verifier. No run or project artifacts needed."""
from io import BytesIO
import unittest

import verify as v

np = v.np


class Accounting(unittest.TestCase):
    def test_id_layout(self):
        a = np.arange(6, dtype="<f8")
        self.assertNotEqual(v.array_id(a), v.array_id(a.reshape(2, 3)))
        self.assertNotEqual(v.array_id(a), v.array_id(a.astype("<f4")))
        self.assertNotEqual(v.array_id(a), v.array_id(np.nextafter(a, np.inf)))
        mask = a > 1
        original = v.array_id(mask)
        mask[1] = ~mask[1]
        self.assertNotEqual(original, v.array_id(mask))

    def test_member_guard(self):
        buf = BytesIO()
        x = np.array([1., 2.])
        np.savez(buf, x=x)
        data = buf.getvalue()
        fields = {"x": ("<f8", (2,))}
        y = v.unpack(data, fields, {"x": v.npy_id(x)})
        self.assertTrue(np.array_equal(y["x"], x))
        with self.assertRaises(ValueError):
            v.unpack(data, fields, {"x": v.npy_id(x+1)})
        with self.assertRaises(ValueError):
            v.unpack(data, {"x": ("<f8", (1, 2))})
        with self.assertRaises(ValueError):
            v.unpack(data, {"y": ("<f8", (2,))})

    def test_csv_identity_and_time(self):
        raw = b"seed,value\n1,3.0\n"
        _, q = v.compare_csv(raw, raw.replace(b"3.0", b"3.00"), 1)
        self.assertFalse(q["equal"])
        self.assertEqual(q["max_abs_diff"], {"value": 0})
        _, q = v.compare_csv(raw, raw.replace(b"3.0", b"3.25"), 1)
        self.assertEqual(q["max_abs_diff"], {"value": .25})
        with self.assertRaises(ValueError):
            v.as_rows(b"seed,seconds\n1,0.25\n")
        with self.assertRaises(ValueError):
            v.as_rows(b"seed,value\n1,1,0.25\n")

    def test_slots_and_keys(self):
        self.assertEqual([len(v.slots(a)) for a in v.ANGLES], [18, 12, 12])
        self.assertEqual(len(set(v.slots(0))), 18)
        self.assertEqual(576*sum(len(v.slots(a)) for a in v.ANGLES), 24192)
        with self.assertRaises(ValueError):
            v.Ledger({"pairs": [dict(seed="1"), dict(seed="1")]})
        t = v.Ledger({"pairs": [dict(seed="1", value="nan")]})
        with self.assertRaises(ValueError):
            t.test("pairs", dict(seed=1, value=0.0))

    def test_exact_tail_bounds(self):
        self.assertEqual(v.lower(0), 0.)
        self.assertAlmostEqual(v.lower(96), .0125**(1/96), places=14)
        self.assertAlmostEqual(v.lower(1), 1-.9875**(1/96), places=14)

    def test_zero_and_weak_derivative(self):
        z, a = v.physical_checks(1701, 37, "null")
        w, b = v.physical_checks(1701, 37, "weak")
        s, c = v.physical_checks(1701, 37, "pit")
        self.assertEqual(z, 0)
        self.assertGreater(w, 0)
        self.assertAlmostEqual(w, .02*s, places=15)
        self.assertTrue(a == b == c <= 2e-13)

    def test_constant_shift(self):
        z = np.zeros((57, 57))
        obs = dict(image=np.zeros((2, 57, 57)), slopes=np.zeros((2, 2)))
        q = v.evaluate(z+.25, z, z, obs, obs["image"], None)
        self.assertEqual((q["n"], q["n_inner"]), (197, 2401))
        self.assertEqual((q["mae_m"], q["depth_m"], q["centered_rms_m"]), (.25, 0., 0.))
        self.assertEqual((q["n_valid"], q["fitted_rms"]), ("", ""))


if __name__ == "__main__":
    unittest.main()
