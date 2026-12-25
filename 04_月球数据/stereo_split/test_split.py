"""Synthetic camera checks before touching unseen metadata."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metadata import Camera, Archive, np
from split import Screen, cap, lower, witness, R, R_MIN


def pair(x):
    K = np.array([[618., 0, 256], [0, 618., 256], [0, 0, 1.]])
    return [Camera(K, np.eye(3), np.array([x+d, 0., -R-6000.])) for d in (-500., 500.)]


class Check(unittest.TestCase):
    def test_counterexample_and_separation(self):
        a, b = pair(0.)
        far = pair(100000.)[0]
        self.assertLessEqual(lower(cap(a), cap(b)), 0.)
        self.assertGreater(lower(cap(a), cap(far)), 4000.)
        self.assertIsNotNone(witness(a, [("close", b)], R_MIN))
        self.assertIsNone(witness(a, [("far", far)], R))
        self.assertEqual(lower(None, cap(b)), 0.)

    def test_partial_and_exact_order(self):
        old = pair(0.)
        props = dict(poses=[a.identity() for a in old], caps=[cap(a) for a in old])
        state = Screen({"nadir/00000": props}, list(zip(["L", "R"], old)))
        entry = {"label": "dynamic/00600", "even_ids": [0, 2, 4], "rank": 1}
        state.evaluate(entry, (pair(3.)*3).__getitem__)
        self.assertEqual(state.rows[-1]["checked"], 1)
        state.evaluate(entry, (pair(100000.)*3).__getitem__)
        self.assertTrue(state.rows[-1]["strict"])
        state.evaluate(dict(entry, label="dynamic/01200"), (pair(100003.)*3).__getitem__)
        self.assertEqual(state.rows[-1]["reason"], "reserved_overlap_possible")
        state.evaluate(dict(entry, label="dynamic/00620"), (pair(-100000.)*3).__getitem__)
        self.assertFalse(state.rows[-1]["strict"])

    def test_reject_unregistered_data(self):
        fake = Archive.__new__(Archive)
        fake.allowed = set()
        with self.assertRaises(ValueError):
            fake.get("dynamic", [0])


if __name__ == "__main__":
    unittest.main()
