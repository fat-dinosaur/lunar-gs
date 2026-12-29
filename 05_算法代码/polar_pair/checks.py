"""Small deterministic controls for match preference, support and replay guards."""
import unittest

import numpy as np

import archive
from predict import select
from registration import setup
from score import measures, paired


class PairChecks(unittest.TestCase):
    def test_patch_choice(self):
        rng = np.random.default_rng(42)
        shape = 21, 150
        a, b = [(rng.integers(0, 256, shape, dtype=np.uint8),
                 rng.integers(0, 256, shape, dtype=np.uint8)) for _ in range(2)]
        mask = np.ones(shape, dtype=bool)
        l = np.full(shape, 65.25)
        r = np.full(shape, 71.75)
        pref, count = select(a, b, l, r, mask, mask)
        self.assertEqual(count, 13 * 70)

        def scalar(v, u, d):
            total = 0.0
            x = np.arange(u-4, u+5)-d
            for left, right in (a, b):
                template = left[v-4:v+5, u-4:u+5].astype(float)
                other = np.stack([np.interp(x, np.arange(len(t)), t) for t in right[v-4:v+5]])
                cov = np.cov(template.ravel(), other.ravel(), ddof=0)
                total += 2*cov[0, 1]/(cov.trace()+32)
            return total

        for v in (4, 10, 16):
            for u in (76, 110, 145):
                self.assertEqual(pref[v, u], scalar(v, u, 71.75) > scalar(v, u, 65.25))
        self.assertFalse(pref[:, :76].any())
        self.assertFalse(pref[:4].any())

    def test_boundaries(self):
        dd = np.array([2., 2.1, 0., 7.])
        dz = np.array([-1000., 1001., -1., 9000.])
        m = np.array([True, True, True, False])
        result = measures(m, dz, dd > 2, dd)
        self.assertEqual((result["bad_px"], result["gross_n"], result["hit_px"]), (1, 1, 2))
        self.assertAlmostEqual(result["gross_share"], .5)
        self.assertIsNone(measures(m & ~m, dz, dd > 2, dd)["mae_mm"])

    def test_transition_direction(self):
        mask = np.zeros((33, 1904), dtype=bool)
        mask[32, [400, 401, 528, 1903]] = True
        z = {k: np.zeros(mask.shape) for k in "FH"}
        z["F"][mask], z["H"][mask] = [-9, 1, -4, 4], [3, -1, 4, 11]
        wrong = {k: np.zeros_like(mask) for k in "FH"}
        wrong["F"][mask], wrong["H"][mask] = [1, 0, 0, 0], [0, 0, 0, 1]
        row = paired("test", "F", "H", mask, z, wrong)
        self.assertEqual([row[k] for k in ("fixed", "broken", "equal_z", "blocks")], [1, 1, 2, 3])
        self.assertEqual((row["worst_u"], row["worst_v"], row["worst_delta_mm"]), (1808, 32, 7))

    def test_replay_rejects_inconsistent_counts(self):
        trial = next(archive.read_rows("pairs.csv"))
        rows = [r for r in archive.read_rows("scores.csv") if r["site"] == trial["site"]]
        union = {r["method"]: r for r in rows if r["domain"] == "union"}
        archive.compare(trial, union)
        with self.assertRaises(ValueError):
            archive.compare(dict(trial, broken=trial["broken"]+1), union)


if __name__ == "__main__":
    setup()
    unittest.main()
