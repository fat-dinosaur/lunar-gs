"""R018 independent constructions, exhaustive small checks, and geometry invariants."""
import math
import unittest
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import product

import audit as a


class R018(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = a.load_geometry()
        cls.same, cls.cross = cls.series["same"], cls.series["cross"]
        cls.graph = list(a.graph_rows(cls.series))
        cls.stress = {(r["case"], r["kind"], r["orbit"]): r for r in a.synthetic(cls.series)}
        cls.points = {p.key: p for e in cls.same for p in (e.a, e.b)}
        cls.zeros = dict.fromkeys(cls.points, 0.)

    def close_pair(self, x, y):
        for u, v in zip(x, y, strict=True):
            self.assertAlmostEqual(u, v, places=10)

    def test_cardinality_and_weight_hierarchy(self):
        self.assertEqual((len(self.same), len(self.cross), len(self.points)), (696, 1883, 1266))
        sites = {p.site for p in self.points.values()}
        frames = {p.frame for p in self.points.values()}
        self.assertEqual((len(sites), len(frames)), (219, 612))
        for edges in (self.same, self.cross):
            track_mass = Counter()
            for e in edges:
                track_mass[e.a.orbit] += e.weight
            self.assertEqual(set(track_mass.values()), {Fraction(1, 8)})
            with self.assertRaises(ValueError):
                a.verify_weights([replace(edges[0], inv=1), *edges[1:]])
        with self.assertRaises(ValueError):
            a.verify_weights(self.same+self.cross)

    def test_graph_rank_without_using_spanning_forest(self):
        # Same frames are complete K2 or K3. Every multi-frame site is
        # connected via its own cross edges, including the third spots.
        frames = Counter(p.frame for p in self.points.values())
        self.assertEqual(Counter(frames.values()), {2: 570, 3: 42})
        self.assertEqual(sum(n-1 for n in frames.values()), 654)
        for subset in a.group(self.cross, lambda e: e.a.site).values():
            pts = {p.key for e in subset for p in (e.a, e.b)}
            seen = {subset[0].a.key}
            for _ in range(len(pts)):
                for e in subset:
                    if seen & {e.a.key, e.b.key}:
                        seen.update((e.a.key, e.b.key))
            self.assertEqual(pts, seen)
        same, cross = self.graph[:2]
        self.assertEqual((same["rank"], cross["rank"], same["union_rank"]), (654, 1043, 1047))
        self.assertEqual((same["cycles"], cross["cycles"]), (42, 840))
        self.assertEqual((same["overlap_rank"], cross["added_by_cross"]), (650, 393))
        self.assertEqual(cross["frame_rank"], cross["added_by_cross"])

    def test_shared_endpoint_counts_direct(self):
        sets = [{e.a.key, e.b.key} for e in self.same]
        other = [{e.a.key, e.b.key} for e in self.cross]
        self.assertEqual(sum(bool(u & v) for u, v in a.combinations(sets, 2)), 126)
        self.assertEqual(sum(bool(u & v) for u in sets for v in other), 4133)
        self.assertEqual(sum(bool(u & v) for u, v in a.combinations(other, 2)), 4307)
        for edges in (self.same, self.cross):
            self.assertEqual(sum(a.footprint(edges).values()), 2)

    def test_channel_rank_and_degeneracy(self):
        same, cross = self.graph[:2]
        self.assertEqual((same["channel_after_frame_rank"], cross["channel_after_frame_rank"]), (4, 4))
        self.assertEqual((same["remaining_rank"], cross["remaining_rank"]), (650, 646))
        self.assertGreater(same["north_rms_left"], .99)
        self.assertLess(max(r["north_rms_left"] for r in self.graph[2:]), .026)
        self.assertEqual(sum(r["channel_rank"] for r in self.graph[2:] if r["kind"] == "same"), 21)
        e = self.cross[0]
        self.assertEqual(a.channel_after_frames([e]), 0)
        self.assertEqual(a.channel_after_frames([e, replace(e, b=replace(e.b, spot=5))]), 1)

    def test_cut_bound_by_enumeration(self):
        edges = self.same
        # Every same frame contains a 3->4 pair, and every triangle has
        # equal total mass on both edges from its third spot.
        split = sum(e.weight for e in edges if 3 in e.pair)
        self.assertEqual(a.max_cut(edges), split)
        rows = list(a.channel_rows(self.series))
        main = [r for r in rows if r["orbit"] == "all" and r["kind"] == "same"
                and (r["spot_a"], r["spot_b"]) == (3, 4)]
        self.assertEqual(main[0]["weight_fraction"], "1388/1449")
        self.assertEqual(sum(r["north_min_m"] > 0 for r in rows if r["orbit"] != "all"), 4)
        self.assertEqual(sum(r["north_max_m"] < 0 for r in rows if r["orbit"] != "all"), 4)

    def test_rectangle_identity_and_channel_cancellation(self):
        rects = a.rectangles(self.series)
        self.assertEqual(len(rects), 393)
        for first, second in rects:
            p, q, r, s = first.a, first.b, second.a, second.b
            self.assertEqual(p.site, s.site)
            def fake(v):
                return v.record**2+v.spot**3+v.orbit*v.spot
            self.assertEqual((fake(s)-fake(r))-(fake(q)-fake(p)), 0)
            x, y, z, w = [v.east*v.north for v in (p, q, r, s)]
            self.assertAlmostEqual((w-z)-(y-x), (w-y)-(z-x), places=10)
        self.assertAlmostEqual(max(abs(e.vector[1]-f.vector[1]) for e, f in rects), .021223)

    def test_shared_reference_bounds_exhaustive(self):
        for x, y, centre, rad in product(range(-2, 3), range(-2, 3), (-2, 1), (0, 1, 3)):
            vals = [abs(x-i/4)-abs(y-i/4) for i in range(4*(centre-rad), 4*(centre+rad)+1)]
            self.close_pair(a.gain_interval(x, y, centre, rad), (min(vals), max(vals)))
        self.close_pair(a.gain_interval(1, 1.4, None), (-.4, .4))
        self.close_pair(a.gain_interval(1, None, 1, missing_gain_bound_m=5), (-5, 5))
        self.assertEqual(a.gain_interval(None, 1, 3), (-math.inf, math.inf))

    def test_exact_scalar_sweep_against_every_knot(self):
        # Eight one-edge tracks. Several extrema lie at internal knots.
        edges = [a.Edge(a.Point(str(i), i, 1, 3, 0., 0.), a.Point(str(i), i, 1, 4, 1., 2.), 0, 8)
                 for i in range(8)]
        def heights(values):
            m = {e.a.key: 0. for e in edges}
            m.update({e.b.key: x for e, x in zip(edges, values, strict=True)})
            return m
        b = [-1, 2, 0, -1, 1, 3, 5, 2]
        c = [1, 3, 2, 2, -1, -2, 5, -1]
        u = [1, -2, 1, 0, 2, 1, -1, 1]
        args = (edges, heights(b), heights(c), heights([0]*8), lambda e: u[e.a.orbit], 2)
        samples = [[abs(x-t*v/2)-abs(y-t*v/2) for x, y, v in zip(b, c, u, strict=True)]
                   for t in range(-4, 5)]
        means = [sum(row)/8 for row in samples]
        self.close_pair(a.coherent_gain(*args), (min(means), max(means)))
        self.close_pair(a.coherent_gain(*args, per_orbit=True),
                        [sum(fn(col) for col in zip(*samples))/8 for fn in (min, max)])

    def test_position_reversal_all_eight(self):
        for kind, edges in self.series.items():
            formula = sum(.01*abs(e.vector[1])*float(e.weight) for e in edges)
            row = self.stress["shift_N5", kind, "all"]
            self.assertAlmostEqual(row["gain_m"], formula)
            self.assertAlmostEqual(row["baseline_mae_m"]-row["candidate_mae_m"], formula)
            self.assertAlmostEqual(self.stress["true_nominal", kind, "all"]["gain_m"], -formula)
            self.close_pair((row["scalar_lo_m"], row["scalar_hi_m"]), (-formula, formula))
            for orbit in {e.a.orbit for e in edges}:
                self.assertGreater(self.stress["shift_N5", kind, orbit]["gain_m"], 0)

    def test_orbitwise_nuisance_contains_global(self):
        for name, kind in product(("fixed_spot", "orbit_spot", "shift_N5"), self.series):
            r = self.stress[name, kind, "all"]
            limits = [r[k] for k in ("lower_m", "orbit_lo_m", "scalar_lo_m", "gain_m",
                                     "scalar_hi_m", "orbit_hi_m", "upper_m")]
            self.assertTrue(all(x <= y+1.e-10 for x, y in zip(limits, limits[1:])))
        self.assertAlmostEqual(self.stress["frame", "same", "all"]["gain_m"], 0., delta=1.e-14)
        self.assertGreater(self.stress["frame", "cross", "all"]["gain_m"], .29)
        self.assertGreater(self.stress["orbit_spot", "same", "all"]["leave_min_m"], .26)

    def test_missing_endpoint_is_not_dropped(self):
        r = self.stress["spot_3", "same", "all"]
        self.assertEqual((r["missing_points"], r["missing_edges"], r["affected_sites"]), (612, 654, 219))
        self.assertFalse(r["complete"])
        self.assertIsNone(r["gain_m"])
        self.assertIsNone(r["candidate_mae_m"])
        self.assertEqual(r["baseline_coverage"], 1.)
        self.assertEqual(r["reference_coverage"], 1.)
        self.assertEqual(r["candidate_coverage"], r["coverage"])
        self.assertAlmostEqual(r["baseline_mae_m"], .3007557451)
        self.assertAlmostEqual(r["upper_m"]-r["lower_m"], 3*(1-r["coverage"]))
        self.assertEqual(self.stress["orbit_8155", "same", "all"]["coverage"], .875)
        self.assertAlmostEqual(self.stress["one_key", "same", "all"]["coverage"], 1-1/184)
        z = dict(self.zeros)
        del z[next(iter(z))]
        q = a.review(self.same, self.zeros, z, self.zeros)["all"]
        self.assertEqual(q["upper_m"], math.inf)
        self.assertIsNone(q["gain_m"])
        self.assertTrue(a.review(self.same, self.zeros, self.zeros, self.zeros)["all"]["complete"])

    def test_reject_bad_values(self):
        with self.assertRaises(ValueError):
            a.index([("a", 1), ("a", 2)])
        for bad in (True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                a.gain_interval(bad, 1, 2)
        with self.assertRaises(ValueError):
            a.gain_interval(0, 1, 2, -1)

    def test_exact_sign_reference(self):
        draws = list(product((0, 1), repeat=8))
        for k in range(9):
            self.assertEqual(a.sign_tail(k), Fraction(sum(sum(d) >= k for d in draws), len(draws)))
        self.assertEqual(a.sign_tail(7), Fraction(9, 256))
        self.assertGreater(2*a.sign_tail(7), Fraction(1, 20))
        self.assertEqual(a.sign_tail(8), Fraction(1, 256))


if __name__ == "__main__":
    unittest.main()
