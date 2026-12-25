"""R010 arithmetic, score, provenance and synthetic failure tests. No terrain code."""
import csv
from fractions import Fraction as Q
from itertools import product
import unittest

import review as r


class Score(unittest.TestCase):
    def test_rank_and_range_identities(self):
        for e in product((-.4, -.1, 0, .1, .4), repeat=3):
            x = (0, *e)
            ref = sum(abs(i-j) for i in x for j in x)/12
            self.assertAlmostEqual(r.score(e), ref)
            radius = max(x)-min(x)
            self.assertLessEqual(.5*radius-1e-14, ref)
            self.assertLessEqual(ref, 2*radius/3+1e-14)

    def test_score_can_hide_three_regressions(self):
        before, after = (.25, -.25, 0.), (.30, .30, .30)
        self.assertTrue(all(abs(y) > abs(x) for x, y in zip(before, after)))
        self.assertAlmostEqual(r.score(before), .25)
        self.assertAlmostEqual(r.score(after), .15)
        self.assertAlmostEqual(r.score(after), r.score((.30, 0, 0)))
        self.assertEqual(r.signed(after)[3:], (0., 0., 0.))

    def test_one_bad_condition_and_map_shift(self):
        old = dict.fromkeys(r.CELLS, (.20, 0., 0.))
        new = dict.fromkeys(r.CELLS, (0., 0., 0.))
        new[r.CELLS[-1]] = (1., 0., 0.)
        bias = dict.fromkeys(r.CELLS, (.5, 0., 0.))
        info = r.red_summary(new, old, bias)
        self.assertAlmostEqual(info["gain_m"], .0375)
        self.assertEqual(info["increase_m"], .8)
        self.assertEqual(info["bias_m"], .5)
        self.assertEqual(info["absolute_m"], 1.)
        self.assertAlmostEqual(info["common_m"], 1/3)
        new.pop(r.CELLS[1])
        with self.assertRaises(ValueError):
            r.red_summary(new, old, bias)
        with self.assertRaises(ValueError):
            r.score((1., float("nan"), 0.))

    def test_common_mode_reconstruction(self):
        for e in ((.1, .1, .1), (.32, -.3, .14), (-.8, 1., 0.)):
            g, a = r.signed(e)[4:]
            c = sum(e)/3
            f = c-(g+a)/3
            for x, y in zip(e, (f+g, f+a, f)):
                self.assertAlmostEqual(x, y)


class Inference(unittest.TestCase):
    def test_tail_independent_recurrence(self):
        for n, k in ((64, 40), (96, 57), (128, 74)):
            row = [1]
            for _ in range(n):
                row = [a+b for a, b in zip(row+[0], [0]+row)]
            self.assertEqual(r.critical(n, Q(1, 20)), k)
            self.assertEqual(r.tail(n, k, Q(1, 2)), Q(sum(row[k:]), 2**n))
            self.assertLessEqual(r.tail(n, k, Q(1, 2)), Q(1, 20))
            self.assertGreater(r.tail(n, k-1, Q(1, 2)), Q(1, 20))

    def test_raw_mean_and_safety_guards(self):
        gains = [.02]*95 + [-1.2]
        result = r.assess(gains, [False]*95 + [True], 0)
        self.assertGreater(result["leave_best_m"], 0)
        self.assertLess(result["sign_p"], .05)
        self.assertEqual(result["gated_p"], 1)
        spike = r.assess([.01]*60 + [-.02]*35 + [1.], [False]*96, 0)
        self.assertLess(spike["leave_best_m"], 0)
        self.assertEqual(spike["gated_p"], 1)
        self.assertLess(spike["sign_p"], .05)

    def test_ties_missing_and_risk(self):
        result = r.assess([.05]*64, [False]*64, .05)
        self.assertEqual(result["wins"], 0)
        result = r.assess([.10]*63+[None], [False]*64, .05)
        self.assertEqual((result["wins"], result["red"], result["gated_p"]), (63, 1, 1))
        result = r.assess([.10]*64, [False]*64, .05, risk_limit=.01)
        self.assertEqual(result["gated_p"], Q(99, 100)**64)
        with self.assertRaises(ValueError):
            r.assess([.10]*64, [False]*63, 0)

    def test_gate_and_holm(self):
        ps = dict(robust=.06, init_mean=.001, anchor=.022, slope_half=.055)
        self.assertEqual(r.family(ps, .05), ())
        ps["robust"] = .04
        self.assertEqual(r.family(ps, .05), ("robust", "init_mean", "anchor"))
        ps["init_mean"] = .019
        self.assertEqual(r.family(ps, .05), ("robust",))
        del ps["anchor"]
        with self.assertRaises(ValueError):
            r.family(ps, .05)

    def test_joint_power_brute_force(self):
        # A small artificial family. Delta=0.1, clean outcomes 0.3 and -0.2.
        n, alpha = 6, Q(2, 5)
        total = 0
        for events in product((0, 1, 2), repeat=n):
            gains = [(.3, -.2, None)[x] for x in events]
            result = r.assess(gains, [False]*n, .1)
            if result["gated_p"] <= alpha:
                total += Q(3, 5)**events.count(0)*Q(3, 10)**events.count(1)*Q(1, 10)**events.count(2)
        self.assertEqual(total, r.power(n, alpha, Q(2, 3), Q(1, 10), Q(3, 2))[-1])
        self.assertTrue(0 < total < 1)

    def test_replication_is_not_independence(self):
        # 64 iid fair signs repeated eight times and treated as 512 iid votes.
        k = r.critical(512, Q(1, 20))
        self.assertGreater(r.tail(64, (k+7)//8, Q(1, 2)), Q(1, 5))


class Provenance(unittest.TestCase):
    def test_only_fixed_development_tables(self):
        with self.assertRaises(ValueError):
            r.blob("unlisted.csv")
        data = r.read_development()
        self.assertEqual(len(data), 176)
        for seed, direction in ((3, 1), (9, -1)):
            def gain(method):
                return [data[seed, c, method][2]-data[seed, c, "curvature"][2] for c in r.CELLS]
            self.assertTrue(all(x > 0 for x in gain("robust")))
            self.assertGreater(direction*sum(gain("slope_half")), 0)
        for name, text in r.tables():
            self.assertEqual((r.DIR/name).read_text(encoding="utf8"), text)
            self.assertTrue(list(csv.DictReader(text.splitlines())))


if __name__ == "__main__":
    unittest.main()
