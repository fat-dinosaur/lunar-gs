"""Boundary and counterexample checks for the E043 audit. No original states needed."""
import unittest

import numpy as np

from raw import CORE, RING, T, VIEWS, X, Y, shifted, support
from replay import ARMS, compare, pair, passing


def synthetic(lo, correct, hi):
    return {(0, idx, "N"): {"identity": val} for idx, val in enumerate((lo, correct, hi))}


class AuditChecks(unittest.TestCase):
    def test_shift_only(self):
        p = pair(synthetic(-0.1, 0.1, 0.3), 0, 0, "N", "identity")
        self.assertAlmostEqual(p["D"], 0.2)
        self.assertAlmostEqual(p["shifted"], 0)
        self.assertAlmostEqual(p["h"], 0.2)
        # Both residuals have one sign, so D can saturate or reverse.
        p = pair(synthetic(0.5, 0.3, 0.1), 0, 0, "N", "identity")
        self.assertAlmostEqual(p["D"], -0.4)
        self.assertNotAlmostEqual(p["D"], 2*p["b"])

    def test_thresholds(self):
        self.assertTrue(passing({"start": 0, "N": 0.02}, 1))
        self.assertTrue(passing({"start": 0.05, "N": 0}, 0))
        self.assertFalse(passing({"start": 0, "N": -0.02001}, 4))
        rows = {(s, j, arm): {"identity": 0.25 if (arm == "R" and j == 0) or
                              (arm != "R" and j == 2) else 0}
                for s in range(8) for j in range(3) for arm in ARMS}

        def verdict():
            return compare(rows, range(8), 0, "identity", "D")[2]

        rows[0, 0, "R"]["identity"] = 0
        self.assertTrue(verdict())
        rows[1, 0, "R"]["identity"] = 0
        self.assertFalse(verdict())
        rows[1, 0, "R"]["identity"] = 0.25
        for s in range(8):
            rows[s, 2, "N2"]["identity"] = 0
        self.assertFalse(verdict())

    def test_joint_support(self):
        def view():
            return {f"{d}{name}_{t}": np.full_like(X, v, dtype=float)
                    for d, t in VIEWS for name, v in (("z", 30), ("w", 0.1))}
        a, b = view(), view()
        ids = np.flatnonzero(RING)
        a["Nw_40"].flat[ids[:50]] = 0.099
        b["Rw_160"].flat[ids[50]] = 0
        self.assertTrue(support([a])[1]["supported"])
        self.assertTrue(support([b])[1]["supported"])
        self.assertFalse(support([a, b])[1]["supported"])

    def test_projection(self):
        z = 30 + 1.2*T
        xyz = np.stack(((X-63.5)*z/96, (Y-47.5)*z/96, z), axis=-1)
        d = shifted(xyz, 1.2)
        self.assertEqual(d["current_core"], CORE.sum())
        self.assertAlmostEqual(d["moving"], 0)
        self.assertAlmostEqual(d["nearest"], 0)
        self.assertAlmostEqual(d["max_dist_px"], 0)


if __name__ == "__main__":
    unittest.main()
