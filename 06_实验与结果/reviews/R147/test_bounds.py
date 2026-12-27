"""Independent identities and adversarial boundary checks, without sample generation."""

import sys
import unittest
from fractions import Fraction as F
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounds as b  # noqa: E402


def exact(d):
    return F(d["fraction"])


class CalibrationTests(unittest.TestCase):
    def test_tied_scores_by_counts(self):
        # Binary max score with mass s at 1. A strict trigger requires <=1 high
        # calibration score. No vector of seeds, scenes or actual scores is used.
        gamma = exact(b.calibration()["bad_cal_one_upper"])
        self.assertEqual(gamma, F(179 * 19**159, 20**160))
        self.assertLess(8 * gamma, F(20558, 10**6))
        for i in range(101):
            s = F(i, 100)
            low = (1 - s)**160 + 160 * s * (1 - s)**159
            self.assertLessEqual(low * s, F(2, 161))
            if s > F(1, 20):
                self.assertLessEqual(low, gamma)
        # Second distinct value, where both values occur, gives threshold 0.
        self.assertGreater(1 - F(9, 10)**160 - F(1, 10)**160, gamma)

    def test_top_eight_using_all_possible_label_positions(self):
        # Second highest calibration at k+2. Count labels in positions 1..k+1.
        ways = [(k + 1) * comb(286 - k, 158) for k in range(129)]
        self.assertEqual(sum(ways), comb(288, 160))
        self.assertEqual(F(sum(ways[7:]), sum(ways)),
                         exact(b.calibration()["pooled_K_gt_6_upper"]))
        self.assertEqual(F(sum(k * t for k, t in enumerate(ways)), sum(ways)),
                         F(256, 161))
        self.assertGreater(F(sum(ways[7:]), sum(ways)),
                           exact(b.calibration()["bad_cal_one_upper"]))

    def test_one_sided_limit(self):
        lo, hi = b.upper_bracket(6)
        self.assertEqual((lo, hi), (F(90417210, 10**9), F(90417211, 10**9)))
        for x, sign in ((lo, 1), (hi, -1)):
            prob = sum(comb(128, k) * x**k * (1-x)**(128-k) for k in range(7))
            self.assertGreater(sign * (20 * prob - 1), 0)
        self.assertLess(b.cdf(128, F(1, 20), 2), F(1, 20))
        self.assertGreater(b.cdf(128, F(1, 20), 3), F(1, 20))


class SignTests(unittest.TestCase):
    def test_all_thresholds_by_pascal(self):
        row = [1]
        for n in range(129):
            reject = [w for w in range(n + 1) if 40 * sum(row[w:]) <= 2**n]
            w = b.critical(n)
            self.assertEqual(reject, list(range(w, n + 1)))
            self.assertEqual(b.power_fixed(n, F(1, 2)), F(sum(row[w:]), 2**n))
            row = [x+y for x, y in zip(row + [0], [0] + row)]
        self.assertEqual([b.critical(n) for n in (0, 5, 6, 32, 64, 128)],
                         [1, 6, 6, 23, 41, 76])
        self.assertEqual(b.tail(0, F(1, 2), 0), 1)

    def test_net_boundaries(self):
        self.assertTrue(204 * 10 < 2048 <= 205 * 10)
        self.assertEqual((b.GAIN, b.ABSOLUTE), (205, 1536))
        for n in range(129):
            for w in range(n + 1):
                low, high = b.net_limits(n, w)
                self.assertLessEqual(low, high)
                self.assertLess(low, b.GAIN)
                self.assertEqual(w >= b.needed(n, 16, 1),
                                 w >= b.critical(n) and high >= b.GAIN)
                self.assertEqual(w >= b.needed(n, 1, 16),
                                 w >= b.critical(n) and low >= b.GAIN)
        self.assertLess(b.net_limits(12, 12)[1], 205)
        self.assertEqual(b.net_limits(13, 13)[1], 208)
        self.assertEqual(b.tail(13, F(1, 2), 13), F(1, 8192))
        self.assertEqual(b.power_random(F(0), F(1)), 0)
        self.assertEqual(b.power_random(F(1), F(1), (1, 1)), 0)
        self.assertEqual(b.power_random(F(1), F(1), (2, 2)), 1)

    def test_joint_power_via_trinomial(self):
        # P(win,loss,tie) = (3,2,15)/20. Sum directly in w, l order.
        sign = both = 0
        for w in range(129):
            for loss in range(129 - w):
                n = w + loss
                if 40 * sum(comb(n, j) for j in range(w, n + 1)) > 2**n:
                    continue
                ways = comb(128, w) * comb(128 - w, loss)
                mass = ways * 3**w * 2**loss * 15**(128 - n)
                sign += mass
                if 16 * (w - loss) >= 205:
                    both += mass
        self.assertEqual(b.power_random(F(1, 4), F(3, 5)), F(sign, 20**128))
        self.assertEqual(b.power_random(F(1, 4), F(3, 5), (16, 16)),
                         F(both, 20**128))


class Counterexamples(unittest.TestCase):
    def test_population_targets(self):
        for name, a, d, net, expected in (
            ("negative_mean", 11, 16, lambda w: 23*w - 2048, F(-3, 256)),
            ("below_ten_pp", 83, 128, lambda w: 4*w - 128, F(51, 512)),
        ):
            ex = b.examples()[name]
            allowed = [w for w in range(76, 129) if 10 * net(w) >= 2048]
            prob = F(sum(comb(128, w) * a**w * (d-a)**(128-w) for w in allowed), d**128)
            self.assertEqual(ex["minimum_wins"], min(allowed))
            self.assertEqual(exact(ex["population_gain"]), expected)
            self.assertEqual(exact(ex["probability_pass"]), prob)
            self.assertGreater(prob, F(1, 40))
            self.assertGreaterEqual(ex["win_pair"][0] * min(allowed)
                                    + ex["loss_pair"][0] * (128 - min(allowed)), 1536)

    def test_recalibration(self):
        q = F(733 * 253**159, 256**160)
        prob = q * F(sum(comb(128, k) * 3**k * 253**(128-k) for k in range(7)), 256**128)
        case = b.examples()["shared_calibration"]
        self.assertEqual(exact(case["unconditional_win_probability"]), q)
        self.assertLess(q, F(1, 2))
        self.assertEqual(exact(case["probability_pass"]), prob)
        self.assertGreater(prob, F(43, 100))

    def test_conditioning_on_guard_by_reversing_sums(self):
        # Given W, K is binomial with 128-W trials and probability 1/10.
        mass = [comb(128, w) * 10**w * sum(comb(128-w, k) * 9**(128-w-k)
                for k in range(min(6, 128-w) + 1)) for w in range(129)]
        case = b.examples()["conditioning_on_eval_guard"]
        joint = F(sum(mass[76:]), 20**128)
        conditional = F(sum(mass[76:]), sum(mass))
        self.assertEqual(exact(case["probability_both"]), joint)
        self.assertEqual(exact(case["probability_sign_pass_given_guard"]), conditional)
        self.assertLess(joint, F(1, 40))
        self.assertGreater(conditional, F(1, 40))


if __name__ == "__main__":
    unittest.main(verbosity=2)
