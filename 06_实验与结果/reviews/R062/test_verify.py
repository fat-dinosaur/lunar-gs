"""Analytic and in-memory mutations only. Never touch the historical proofs."""
from fractions import Fraction as F
import unittest

from bounds import CAP, D, H, S, W, column, hull, ideal, need, roots, supports
from verify import Dual, SCALE, literal


def witness():
    # A descending step at 0.5. Both frames are the same, true shift 0.
    step = {"edges64": [32], "values262144": [2**18, 0], "modes": []}
    y = [x//(W//SCALE) for x in ideal(step, 0)[4:13]]
    c = [0, 0, 0, 0, 1, -1, 0, 0, 0]*2
    ticks = [-1024, 0, 1024]
    mass = sum(map(abs, c))
    response = F(sum(w*t for w, t in zip(c, y+y, strict=True)), SCALE)
    eps = F(1, 2**28)
    pad = mass*(F(26, S)+F(1, 2**56)+F(9, 32*H**2))
    gaps = [response-mass*eps-pad-F(literal(c, t), S*H) for t in ticks]
    need(gaps[0] > 0 and gaps[2] > 0 >= gaps[1], "endpoint-only false rejection")
    return c, y+y, [float(x) for x in gaps]


class Tests(unittest.TestCase):
    def test_bend_required(self):
        c, v, gaps = witness()
        print("endpoint-only gaps [-.5,0,.5]", gaps)
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            column(c, [-1024, 1024], v, SCALE >> 28)

    def test_noise_required(self):
        # f=0, one negative admissible measurement. Dropping epsilon would exclude all d.
        eps = SCALE >> 10
        v = [-eps]+[0]*17
        c = [-1]+[0]*17
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            column(c, [-1024, 1024], v, eps)
        self.assertGreater(column(c, [-1024, 1024], v, 0)[1][0], 0)

    def test_strict_equality(self):
        pad = (26 << 26)+1+(9 << 35)
        c = [-1, -255]+[0]*16
        for u in (0, 1):
            with self.assertRaisesRegex(ValueError, "nonpositive"):
                column(c, [-1, 1], [-pad+u]+[0]*17, 0)
        self.assertGreater(column(c, [-1, 1], [-pad-1]+[0]*17, 0)[1][0], 0)

    def test_phase_and_overflow(self):
        c = [0]*17+[CAP]+[0]*16
        rev = [0]*33+[CAP]
        ticks = [-1024, -1023, -9, -2, 2, 3, 4, 5, 6, 8, 1024]
        for col in [c, rev]:
            self.assertEqual(supports(col, ticks), [literal(col, t) for t in ticks])
        c[0] = 1
        with self.assertRaisesRegex(ValueError, "mass"):
            column(c, [0, 1], [0]*34, 0)

    def test_invalid_partition(self):
        for ticks in ([0], [-1025, 0], [0, 1025], [0, 1, 1], [2, 1], [0, True], [.1, 1]):
            with self.assertRaisesRegex(ValueError, "ticks"):
                column([1]+[0]*17, ticks, [0]*18, 0)
        for val in (True, 1.0):
            with self.assertRaisesRegex(ValueError, "integer column"):
                column([val]+[0]*17, [-1, 1], [0]*18, 0)

    def test_gap_and_conflict(self):
        self.assertEqual(hull([(-1024, -7), (-6, 100), (100, 1024)]),
                         ("bounded", [-7/D, -6/D]))
        self.assertEqual(hull([(100, 200)]), ("unknown", [-.5, .5]))
        self.assertEqual(hull([(-1024, 0), (0, 1024)]), ("conflict", [-.5, .5]))

    def test_tamper_interval(self):
        cert = dict(version="E018.displacement.1", cuts=[], status="bounded",
                    interval=[1/D, .5], endpoint_evals=0, lp_calls=0)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            Dual().check("fake", [0]*18, 0, cert)
        cert.update(status="unknown", interval=[-.5, .5], endpoint_evals=513)
        with self.assertRaisesRegex(ValueError, "budget"):
            Dual().check("fake", [0]*18, 0, cert)

    def test_outward_root(self):
        for flag in (True, False):
            self.assertEqual(roots(4, -4, 1, 1024, flag), (512, 512))
            lo, hi = roots(4, -4, 2, 1024, flag)
            self.assertGreater(lo, hi)
            lo, hi = roots(8, -8, 1, 1024, flag)
            self.assertTrue(lo <= 149 and hi >= 875)


if __name__ == "__main__":
    unittest.main()
