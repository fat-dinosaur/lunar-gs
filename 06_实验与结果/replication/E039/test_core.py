"""No observational or kernel reads. Run before the restricted smoke test."""
import unittest
from core import (np, bits, places, KS, mapping, moments, transition, decisions,
                  score, graph, eligible, paired)
from measure import corners, exclusions, isolated


class Tests(unittest.TestCase):
    def test_integer_and_border(self):
        xy = np.array([[1., 1.25, 4.]])
        addr = corners(xy, np.array([[2., 2., 4.]]), [0, 5, 0, 5])
        a = np.zeros((5, 5), bool)
        a[2, 2] = True
        b = np.zeros_like(a)
        b[3, 3] = True
        m = exclusions(a, b)
        self.assertEqual(isolated(m["C"], addr).tolist(), [True, False, True])
        self.assertEqual(isolated(m["H"], addr).tolist(), [False, False, True])
        self.assertEqual(isolated(m["K"], addr).tolist(), [False]*3)
        self.assertFalse(m["K"][0, 0])

    def test_odd(self):
        p = mapping(np.arange(5), np.arange(5), "N")
        self.assertEqual(p[:5].tolist(), [2, 3, 4, 0, 1])
        legs, m = transition(np.arange(5), np.arange(4), "N")
        self.assertEqual(legs["D"][0].tolist(), [0, 1, 3])
        self.assertEqual(legs["R"][0].tolist(), [0, 2, 3])
        self.assertEqual((m["xor"], m["shared"]), (2, 2))
        a = np.array([2, 64, 128, 1, 0])
        for axis in "EN":
            ordered = sorted(a, key=lambda i:(i % 64, i//64) if axis == "E" else (i//64, i % 64))
            self.assertEqual(mapping(a, a, axis)[ordered].tolist(), ordered[2:]+ordered[:2])

    def test_reordering_changes_sign(self):
        legs, m = transition(np.arange(6), np.arange(4), "N")
        self.assertEqual((m["D"], m["shared"], m["xor"]), (2, 0, 0))
        # Same two first endpoints. No change of their intensities.
        signals = np.zeros((2, 8, 4096))
        signals[0, :, 3] = 1.
        signals[1, :, :4] = [1., 0., 1., 0.]
        z = moments(signals, legs)
        self.assertEqual([z[s][0][-1] for s in ("old", "swap")], [.25, -.25])
        self.assertEqual(score(legs["old"], z["old"])["F_ok"], 0)

    def test_missing(self):
        h = bits(np.zeros(4096, bool))
        self.assertEqual(len(places(h)), 0)
        g, _ = graph(dict.fromkeys("CHJK", h))
        z = moments(np.zeros((2, 8, 4096)), g)
        self.assertTrue(all(v is None for v in z.values()))
        tab = {k:{s:score(e, z[s]) for s, e in g.items()} for k in KS}
        r = decisions(tab, "TF")
        self.assertEqual(r["fixed"]["CJ"]["gate"], "insufficient")
        v = r["reordered"]["J"]["identity"]
        self.assertEqual((v["common"], v["ties"], v["both_missing"]), (0, 0, 15))

    def test_threshold_and_quadrants(self):
        a = np.r_[0:64, 2048:2112]
        b = np.arange(128)
        self.assertTrue(eligible(a, a))
        self.assertFalse(eligible(a, b))
        self.assertFalse(eligible(a[:-1], a[:-1]))
        good = [[9e-6, 9e-6, 9e-6]]*8
        row = score((a, a), good)
        self.assertEqual(row["T"], 1.)
        good[0] = [8.99e-6, 9e-6, 0.]
        row = score((a, a), good)
        self.assertEqual((row["F"], row["TF_ok"]), (-1., 0))
        self.assertEqual(paired([row], "TF")["wins"], 0)
        with self.assertRaises(ValueError):
            score((a, a), [[1., 1., 1.1]]*8)


if __name__ == "__main__":
    unittest.main()
