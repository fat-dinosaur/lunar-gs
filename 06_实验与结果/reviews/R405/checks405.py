"""Hand cases. In-memory only."""
import sys
from pathlib import Path
import struct
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score405 import (np, strong, alt, transition, joint, diff, summary, FB,
                      flow_keys, Q, decision, JOBS, origin)
from lock405 import DELTA
from single391 import parse
from audit391 import view_z
from audit405 import flatten


class Examples(unittest.TestCase):
    def test_neither_center_nor_inverse_mean(self):
        def blend(a):
            return (.5*1+.5*a*2)/(.5+.5*a)
        self.assertAlmostEqual(blend(.5), 4/3)
        self.assertAlmostEqual(blend(.25), 1.2)
        self.assertNotAlmostEqual(1/blend(.5), (2+1/2)/3)
        self.assertGreater(abs(blend(.25)-1.35), abs(blend(.5)-1.35))

    def test_equal_total_is_not_protection(self):
        a, b = np.array([1000., 1011.]), np.array([np.nan, 1010.])
        r = transition(a, b, np.full(2, 1000.), np.ones(2, bool))
        self.assertEqual((r["net"], r["flips"], r["lost_good"], r["gain"]), (0, 2, 1, 1))

    def test_alpha(self):
        a, z = np.array([.5, .49, 1e-6]), np.array([.9, 2., 0.])
        np.testing.assert_equal(view_z(a, z, "half"), [900., np.nan, np.nan])
        np.testing.assert_equal(view_z(a, z, "native"), [900., 2000., np.nan])

    def test_slot(self):
        a = flatten(np.array([2., 3.]), np.array([0, 513]))
        self.assertTrue(a[1, 1] == 3000 and np.isnan(a[0, 1]))
        self.assertAlmostEqual((FB/a[0, 0]-DELTA)+DELTA, FB/2000.)

    def test_pfm(self):
        for order, factor in (("<", "-0.003922"), (">", "1")):
            blob = f"Pf\n3 2\n{factor}\n".encode()+struct.pack(order+"6f", np.nan, 3, 5, -np.inf, -1, np.inf)
            d = parse(blob, size=(3, 2), crop=(1, 0, 3, 2))[0]
            np.testing.assert_equal(d, [[-1., np.nan], [3., 5.]])
            self.assertGreater(FB/(d[0, 0]+DELTA), 0)

    def test_relief(self):
        target = np.array([[1000., 0., 0., 0., 1020.]]*3)
        pred = target.copy()
        pred[:, -1] = [1000., 980., np.nan]
        r = summary(diff(pred, "x4"), diff(target, "x4"), np.ones((3, 1), bool))
        self.assertEqual((r["flat_reverse"], r["relief_missing"]), (2, 1))
        self.assertAlmostEqual(r["cap100"], 160/3)

    def test_not_best_restart(self):
        self.assertFalse(strong([9, 12], [8, 8])["win"])
        self.assertFalse(strong([9, 10], [8, 8])["win"])
        self.assertTrue(strong([10, 11], [8, 8])["win"])
        self.assertEqual(origin("gray"), "group")
        self.assertEqual(origin("pin"), "pin")
        self.assertEqual(alt("free.b0", True), "b0.free.loose")
        self.assertEqual(len(flow_keys()), 234)

    def test_four_states(self):
        keys = dict(Q)["train0"]
        planes = dict(zip(keys, np.array([[100., 130.], [130., 100.],
                                           [np.nan, 120.], [100., 130.]]), strict=True))
        self.assertEqual(joint(planes, np.full(2, 100.), np.ones(2, bool), keys),
                         {"2102": 1, "1211": 1})

    def test_safety_overrides(self):
        idx = {}
        for k in ["group", "z0.group"]+[f"b{b}.{m}" for m in JOBS for b in (0, 1)]+[
                s for m in JOBS for s in (origin(m), "z0."+origin(m))]:
            for kind, groups in (("points", ("O", "H", "all")), ("x4", ("all", "OO", "HH", "contrast"))):
                for g in groups:
                    idx[kind, k, g] = dict(ok10=100 if k.endswith(".mix") else 50, cap100=12., old_loss=0)
        self.assertTrue(decision(idx, False)["mix"]["passes"])
        idx["points", "b0.mix", "O"]["old_loss"] = 1
        self.assertFalse(decision(idx, False)["mix"]["passes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
