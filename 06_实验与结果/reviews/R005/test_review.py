"""Algebraic checks only. No empirical arrays, random numbers or terrain calls."""
from fractions import Fraction as Q
from statistics import median
import unittest

from exact_review import block, critical, examples, geometric_bounds, inverse, next_design, tail


class JointDecision(unittest.TestCase):
    def test_boundary_and_cap_ambiguity(self):
        # L falls by 50 and the P absolute error grows by 25 in each construction.
        tie = ((100, 0, 0), (125, 75, 0))
        self.assertFalse(block(tie, tie)["pass_block"])  # M would violate the cap
        guarded = ((100, -50, 0), (125, 25, 0))
        self.assertTrue(block(guarded, guarded)["pass_block"])
        self.assertFalse(block(guarded, guarded, inclusive=False)["pass_block"])

    def test_joint_not_per_diameter(self):
        a = ((-300, 0, 0), (-100, 0, 0))
        b = ((-100, 0, 0), (-180, 0, 0))
        self.assertFalse(block(b, b)["pass_block"])
        self.assertTrue(block(a, b)["pass_block"])
        self.assertFalse(block(a, None)["pass_block"])

    def test_every_world_can_worsen(self):
        r = examples()["all_worse"]
        self.assertEqual(r["added_mm"], [10, 10, 10])
        self.assertEqual(r["gain_mm"], 200)
        self.assertTrue(r["pass_block"])
        self.assertFalse(examples()["hidden_gain"]["pass_block"])

    def test_single_world_and_albedo_gains_can_hide_geometry_loss(self):
        r = examples()["all_improve_except_geometry"]
        self.assertTrue(r["decision"]["pass_block"])
        self.assertEqual(r["decision"]["added_mm"], [-10, -10, -10])
        self.assertEqual(r["decision"]["gain_mm"], 200)
        self.assertEqual(r["signed_mm"], [{"geometry": -100, "albedo": 300},
                                          {"geometry": -480, "albedo": -280}])

    def test_weight_and_center_contributions(self):
        first, second = (0.2, 0.75), (0.4, 2/3)
        for (a, b), expected in [(first, 0.25), (second, 0.5)]:
            opacity = a + (1-a)*b
            self.assertAlmostEqual(opacity, 0.8)
            self.assertAlmostEqual(a/opacity, expected)
        z0, g0, z1, g1 = 0, 200, 50, 100
        self.assertEqual(g0-g1, (z0-z1) + (z1-g1) - (z0-g0))
        self.assertLess(z0-g1, 0)
        self.assertGreater(g0-g1, 50)

    def test_rank_reversals(self):
        self.assertEqual(examples()["mask_gain_mm"], {"full": -50, "shared": 100})
        self.assertEqual(examples()["coupling"],
                         {"shared": 1, "independent": 0.25, "opposite": 0})
        self.assertLess(examples()["mean_gain_mm_at_22"], 0)

    def test_pairwise_cycle_at_75_percent(self):
        a, b, c = [None, 200, 0], [0, None, 200], [200, 0, None]
        for x, y in ((a, b), (b, c), (c, a)):
            common = [0, 0, 100, 200, 200]
            pairs = [(i, j) for i, j in zip(x, y) if None not in (i, j)]
            self.assertEqual(len(pairs) + len(common), 6)
            self.assertEqual([median(common + list(z)) for z in zip(*pairs)], [50, 150])

    def test_does_not_commute_with_subtraction(self):
        p, m = [1, 2, 4], [0, 2, 3]
        self.assertEqual(median(p)-median(m), 0)
        self.assertEqual(median([x-y for x, y in zip(p, m)]), 1)


class DesignMath(unittest.TestCase):
    def test_entire_null_distribution_by_integer_recurrence(self):
        ways = [1]
        for _ in range(32):
            ways = [x+y for x, y in zip([0]+ways, ways+[0])]
        for k in range(34):
            self.assertEqual(tail(32, k, Q(1, 2)), Q(sum(ways[k:]), 2**32))
        self.assertEqual(critical(32), 22)
        self.assertEqual(sum(ways[22:]), 107594213)
        self.assertEqual(sum(ways[21:]), 236618693)

    def test_exact_power_without_sampling(self):
        self.assertEqual(tail(32, 22, 1), 1)
        self.assertEqual(tail(32, 22, 0), 0)
        self.assertAlmostEqual(float(tail(32, 22, Q(7, 10))), 0.6440177486549022)
        self.assertLess(tail(32, 22, Q(73663, 100000)), Q(4, 5))
        self.assertGreater(tail(32, 22, Q(73664, 100000)), Q(4, 5))
        self.assertAlmostEqual(inverse(32, 22, Q(4, 5)), 0.7366305962883203)
        self.assertEqual(next_design(Q(7, 10))["n"], 37)

    def test_dependence(self):
        self.assertTrue(tail(16, 11, Q(1, 2)) > Q(1, 10))
        self.assertTrue(tail(8, 6, Q(1, 2)) == Q(37, 256))

    def test_joint_power_and_inverted_boundary(self):
        self.assertAlmostEqual(float(tail(32, 22, Q(9, 10)**5)), 0.175025093398078)
        self.assertAlmostEqual(float(tail(32, 22, Q(1, 4))), 2.40614390559842e-7, places=16)
        self.assertLess(inverse(32, 22, Q(1, 40)), 0.5)
        self.assertGreater(inverse(32, 22, Q(1, 20)), 0.5)
        for rate, first_n in [(60, 158), (65, 69), (70, 37), (75, 23), (80, 18)]:
            design = next_design(Q(rate, 100))
            self.assertEqual(design["n"], first_n)
            self.assertGreaterEqual(design["power"], 0.8)
            self.assertLessEqual(design["size"], 0.05)

    def test_shift_and_parallax(self):
        from math import cos, radians, sin
        b = geometric_bounds()
        a = radians(16)
        # The displacement fixes first-view u and reduces second-view u.
        delta = b["unmodeled_positive_ray_shift_m"]
        dx, dz = delta["dx"], delta["dz"]
        self.assertAlmostEqual(dx*cos(a) + dz*sin(a), 0)
        self.assertAlmostEqual(dx*cos(a) - dz*sin(a), -0.175)
        parallax = b["center_parallax_magnitude_px"]
        self.assertLess(parallax["4"][1], parallax["16"][0])
        self.assertAlmostEqual(parallax["4"][0], 0.14509346538778065)

    def test_analytic_envelopes(self):
        b = geometric_bounds()
        self.assertLess(b["combined"], 0.87)
        self.assertLess(b["max_mimic"], 1)
        self.assertGreater(b["projection_derivative_min"], 0.72)
        self.assertGreater(b["contrast_min_m"]["8"], .342)
        self.assertGreater(b["contrast_min_m"]["12"], .513)
        self.assertLess(b["contrast_max_m"]["12"], 1.45)
        self.assertTrue(examples()["direction"]["pass_block"])


if __name__ == "__main__":
    unittest.main()
