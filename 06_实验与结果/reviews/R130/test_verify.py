"""Small analytic checks and in-memory mutations. Does not write to the archive."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as v
import exact as e


class TestGrid(unittest.TestCase):
    def test_plane_impulses_and_period(self):
        # The central impulse hits 9 full discs, each with 4 outgoing/incoming
        # differences. Plane removal only subtracts a constant in this case.
        np = e.np
        i, j = np.indices((65, 65))
        z = np.stack((i-3*j+7, 0*i+1, (i == 32) & (j == 32),
                      (-1)**i, (i == 0) & (j == 0))).astype(float)
        k, t = e.integerize(z)
        q0, q1, w = [v.unpack(e.triangle(*pair), len(z))
                     for pair in (*e.risk(k, t), e.detail(k, t))]
        for gram in (q0, q1, w):
            self.assertEqual(gram[0], [0]*5)
            self.assertEqual(gram[1], [0]*5)
        self.assertEqual(q0[2][2], F(4224, 4225**2))
        self.assertEqual(q1[2][2], F(36, 81*7434))
        self.assertEqual(q1[3], [0]*5)  # non-affine; fourth-neighbour differences cancel
        self.assertGreater(w[3][3], 0)
        # Central impulse: sum of leverages over its 25 relative positions is 3.
        self.assertEqual(w[2][2], F(22, 25*4225))
        # Corner lives in just one window. Use a direct plane fit, Gauss-Jordan.
        rows = [([1, a, b], F(1, (a+1)*(b+1))) for a in range(5) for b in range(5)]
        M = [[sum(wt*x[a]*x[b] for x, wt in rows) for b in range(3)]
             +[int(a == 0)] for a in range(3)]
        for a in range(3):
            M[a] = [F(el, M[a][a]) for el in M[a]]
            for b in range(3):
                if b != a:
                    M[b] = [s-M[b][a]*t for s, t in zip(M[b], M[a], strict=True)]
        self.assertEqual(w[4][4], (1-M[0][3])/4225)
        self.assertEqual(w[2][4], 0)


class TestSigns(unittest.TestCase):
    def test_baseline_and_lower_energy(self):
        # b=d_j=1, r=3/4, ell=1/2; the Q terms need the baseline shift.
        mats = [[[F(1)]*6 for _ in range(6)]]*3
        x = [F(3, 4)]+[F(0)]*5
        a = [[F(1, 8)]*5]*2+[[F(1, 2)]*5]
        h = v.check_point(mats, a, F(1, 4), F(1), x)
        self.assertEqual(h["slack"], [F(-3, 8)]*10+[F(1, 4)]*5)
        self.assertFalse(h["blocked"])
        a = [[F(-1, 2)]*5]*2+[[F(1, 2)]*5]
        h = v.check_point(mats, a, F(3, 4), F(1), x)
        self.assertTrue(h["blocked"])
        self.assertFalse(h["strong"])
        h = v.check_point(mats, a, F(7, 8), F(1, 2), x)
        for flag in ("blocked", "strong", "upper", "base_upper", "valid_energy"):
            self.assertFalse(h[flag])

    def test_dual_equality_and_failure(self):
        # Independent basis; y1 >= 5/8. Optimal y0=1/2 gives min R-C=9/64.
        I = [[F(int(i == j)) for j in range(6)] for i in range(6)]
        a = [[F(0)]*5 for _ in range(3)]
        a[0][0] = F(5, 8)
        lam = [5*v.DEN//4]+[0]*14
        self.assertEqual(v.six_exclusion([I]*3, a, lam), F(9, 64))
        for nums in ([-1]+lam[1:], [0]*15, lam[:-1]):
            with self.assertRaises(ValueError):
                v.six_exclusion([I]*3, a, nums)
        a[0][0] = F(1, 2)
        with self.assertRaises(ValueError):
            v.six_exclusion([I]*3, a, [v.DEN]+lam[1:])  # gap exactly zero

    def test_mutations(self):
        for name in v.LOCK:
            raw = (v.HERE/name).read_bytes()
            with patch.object(Path, "read_bytes", return_value=raw+b" "):
                with self.assertRaises(ValueError):
                    v.load(name)
        data = v.load("constraints.json")["rows"]
        w = v.load("witness.json")["rows"]
        with self.assertRaises(ValueError):
            v.keyed(w[:-1]+[w[0]])
        for row, witness in zip(data, w, strict=True):
            x = v.coefficients(witness)
            W = v.unpack(row["matrices"][2], len(x))
            neg = [-c for c in x]
            self.assertLess(v.dot(W[0], neg), 0)
        with self.assertRaises(ValueError):
            v.unpack({"den": 0, "lower": [5]}, 1)

    def test_integer_rounding(self):
        for r in (F(0), F(1, 3), F(25, 16), F(1, 10**36)):
            k = v.ceil_norm(r)
            self.assertLessEqual(r, F(k, v.UNIT)**2)
            if k:
                self.assertGreater(r, F(k-1, v.UNIT)**2)
            self.assertLessEqual(v.floor(-r), -r*v.UNIT)
            self.assertGreater(v.floor(-r)+1, -r*v.UNIT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
