"""Counterexamples on invented data only. Never generates stereo candidates."""
from pathlib import Path
import struct
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score402 import (np, FB, DELTA, KEYS, ROLES, parse, summary, transition,
                      joint, calculate, diff, export)
from audit402 import scalar_composite, linear
from audit391 import view_z


class Counterexample(unittest.TestCase):
    def test_disparity_and_metre(self):
        d = -9.059
        self.assertAlmostEqual(FB/(d+DELTA), 3667.11761846)
        z = np.array([FB/(d+DELTA)/1000])
        self.assertAlmostEqual(view_z(np.ones(1), z, "half")[0], 3667.11761846)
        self.assertGreater(abs(FB/(d+2*DELTA)-1000*z[0]), 1000.)

    def test_roi(self):
        for order, scale in (("<", "-0.003922"), (">", "1.0")):
            b = f"Pf\n3 2\n{scale}\n".encode()+struct.pack(order+"6f", -np.inf, 3, 7, np.nan, -1, np.inf)
            a, _ = parse(b, size=(3, 2), crop=(1, 0, 3, 2))
            np.testing.assert_equal(a, [[-1., np.nan], [3, 7]])
            with self.assertRaises(ValueError):
                parse(b, size=(2, 3), crop=(0, 0, 2, 2))

    def test_row_does_not_take_farther_endpoint(self):
        a = np.array([[300., np.nan, np.nan, 600.], [np.nan]*4])
        b = linear(a)
        np.testing.assert_equal(b, [[300, 400, 500, 600], [300, 300, 600, 600]])

    def test_alpha(self):
        p = np.array([.50, .499, 1e-6])
        z = np.array([1., 2., 0.])
        np.testing.assert_equal(view_z(p, z, "half"), [1000., np.nan, np.nan])
        np.testing.assert_equal(view_z(p, z, "native"), [1000., 2000., np.nan])

    def test_front_and_tie(self):
        g, a, z = scalar_composite(np.array([2., 1.]), np.array([1, 2]),
                                   np.array([0., 1.]), np.array([.5, .5]))
        self.assertEqual((g, a), (.5, .75))
        self.assertAlmostEqual(z, 4/3)
        self.assertNotAlmostEqual(1/z, (2+1/2)/3)
        g, _, _ = scalar_composite(np.ones(2), np.array([1, 0]), np.array([0., 1.]), np.full(2, .5))
        self.assertEqual(g, .5)

    def test_no_cancellation(self):
        t = np.array([100., 100., 100., 100., np.nan])
        mask = np.ones_like(t, dtype=bool)
        a, b = np.array([100., 130., 111., np.nan, 0.]), np.array([np.nan, 90., 111., 300., 0.])
        r = transition(a, b, t, mask)
        self.assertEqual((r["net"], r["flips"], r["lost_good"], r["common"]), (0, 2, 1, 2))
        self.assertLess(r["common_mae_b"], r["common_mae_a"])
        self.assertGreater(summary(b, t, mask)["cap100"], summary(a, t, mask)["cap100"])
        states = dict(zip(KEYS, (a, b, b, a), strict=True))
        self.assertEqual(joint(states, t, mask), {"2002": 1, "1221": 1, "1111": 1, "0110": 1})

    def test_sign_and_missing(self):
        t = np.array([[100., 0, 0, 0, 120.], [80., 0, 0, 0, 95.]])
        p = t.copy()
        p[:, -1] = [100., np.nan]
        r = summary(diff(p, "x4"), diff(t, "x4"), np.ones((2, 1), bool))
        self.assertEqual((r["flat_reverse"], r["relief_missing"], r["cap100"]), (1, 1, 60))

    def test_full_ledger(self):
        d = np.arange(24.).reshape(3, 8)
        z = FB/(d+DELTA)
        planes, direct = {}, {}
        for k in ROLES:
            planes[k] = planes[k+".main"] = planes[k+".main_loose"] = z
            direct[k] = d
        for k in ("group", "pin"):
            planes[k+".small"] = planes[k+".small_loose"] = z
        p = np.ones(d.shape, bool)
        o = np.indices(z.shape)[0] < 2
        x = np.ones((3, 4), bool)
        y = np.ones((2, 8), bool)
        table, result = calculate(d, planes, direct,
                                  (dict(all=p, O=o, H=~o), dict(all=x, OO=x, HH=x, contrast=x),
                                   dict(all=y)))
        self.assertFalse(result["pass_complete"])
        self.assertEqual(len(table["points"]), 111)
        self.assertTrue(all(v["status"] == "2222" for v in table["joint"]))
        self.assertTrue(all(export(v) for v in table.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
