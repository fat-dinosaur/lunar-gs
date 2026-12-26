"""Synthetic property tests and one sharp development-box diagnostic."""
import unittest
from fractions import Fraction as F
from oracle import (T, U, X, Y, CENTERS, SIDES, np, audit, check, ticks, diff, bound,
                    expand, graph, masks, orbit_gap, union, optimum, candidates)
from examples import worlds, switch, pairs
from paired_relief import generate
from shape_continuum import estimate
from shape_evidence.outer import outer


class TestAudit(unittest.TestCase):
    def test_two_signs_and_zero_denominator(self):
        z = (X+Y-32)*U
        for lo, hi, expected in ((z, z, None), (z, z+144*U, 0), (z-144*U, z+144*U, 0)):
            v, b, _ = audit(z, lo, hi, "soft")
            self.assertEqual(len(b.caps), 50)
            self.assertEqual(bound(v, b.caps), expected)
            self.assertFalse(v.any())

    def test_real_height_not_action_grid(self):
        for c in ((14, 18), (18, 14), (16, 16)):
            x, y = c
            d = np.maximum(abs(X-x), abs(Y-y))
            # Work with 3*f. For all nonzero cells f is off the 2^-40 m grid.
            f3 = U*np.where(d < 13, 9*(13-d)+1+(X+Y//2) % 2, 0)
            self.assertTrue(np.all(f3[d < 13] % 3))
            for s in (-1, 1):
                z = (2*X-Y-16)*U
                a = z+(s*f3)//3
                b = z-((-s*f3)//3)
                v, support, _ = audit(z, a, b, "soft")
                self.assertEqual(list(support.caps), [(s, CENTERS.index(c))])
                for r, w in ((s*f3, 3*v), (diff(s*f3), 3*diff(v))):
                    check(abs(r)-abs(r-w) == abs(w), "off-grid safety")
                core, _ = masks(c)
                actual = F(int(3*s*v[core].sum()), int(f3[core].sum()))
                self.assertLessEqual(bound(v, support.caps), actual)

    def test_mirror_tangency_and_exclusion(self):
        for kind in ("point", "edge"):
            z, good, bad, _ = worlds(kind)
            for s in (-1, 1):
                plane, t, invalid = [s*r[:, 8:41]*U for r in (z, good, bad)]
                v, _, _ = audit(plane, plane+t, plane+t, "soft")
                check(v == t, "singleton action")
                # One fine unit beyond a tight mirror inequality.
                b = plane+t+np.sign(invalid-t)
                self.assertFalse(any(q.gap == 0 for q in candidates(plane, b, b, "soft")))
                with self.assertRaisesRegex(ValueError, "no compatible"):
                    estimate(plane/T, b/T, b/T, family="soft")

    def test_empty_outside_support_and_off_grid_input(self):
        z = (X-Y)*U
        b = z.copy()
        b[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "no compatible"):
            estimate(z/T, b/T, b/T, family="soft")
        v = z/T
        v[0, 0] += 0.5/T
        with self.assertRaisesRegex(ValueError, "grid"):
            estimate(z/T, z/T, v, family="soft")

    def test_indistinguishable_both_signs(self):
        for r in pairs():
            h = r["wrong_width"]
            self.assertEqual((h["worse1089"], h["worse198"]),
                             (1, 0) if r["example"] == "point" else (0, 1))
            self.assertEqual(r["refit_plus_one"]["both"], 1)

    def test_switch_has_jump(self):
        self.assertEqual([r["loss_m"] for r in switch()], ["0", "3/32", "3/32", "3/32"])

    def test_graph_all_pairs(self):
        # Compare all source and target pairs at two relaxed widths.
        p, s = graph("plain"), graph("soft")
        self.assertTrue(np.all((p-s >= 0) & (p-s <= 14*52*U)))
        for step in (1, 4):
            check(np.minimum(p, s+step*U) == graph("soft", step), "exact relaxation")

    def test_sharp_contrast_bound(self):
        # Construct the attaining world, not just two unrelated marginal extrema.
        scene = generate(bytes(range(32)), 3)[0]
        z = ticks(scene["initial_m"])
        a, b = map(ticks, outer(scene["codes"]).envelope_m())
        cases = list(candidates(z, a, b, "soft"))
        nominal = union(cases, "soft")
        v = optimum(z, nominal)
        self.assertTrue(all(not q.gap or q.gap > U for q in cases))
        wide = union(cases, "soft", U)
        dv = diff(v)
        adverse = np.where(dv >= 0, wide.dl, wide.dh)
        loss = abs(adverse-dv)-abs(adverse)
        self.assertEqual(loss.max(), 2*U)
        y, col = np.argwhere(loss == 2*U)[0]
        hits = []
        for q in cases:
            if q.gap:
                continue
            x0, y0 = c = CENTERS[q.index]
            i, j = ((y-y0+13)*27+x-x0+13 for x in (SIDES[col], 16))
            if max(abs(y-y0), abs(SIDES[col]-x0), abs(16-x0)) >= 13:
                continue
            if q.sign*dv[y, col] < 0:
                i, j = j, i
            lo = np.maximum(q.grid_lo, q.lo-U)
            hi = np.minimum(q.grid_hi, q.hi+U)
            f = expand(np.minimum(hi, lo[i]+graph("soft", 1)[i]), c)
            check(orbit_gap(f, c) <= U, "realizable relaxation")
            check((a <= z+q.sign*f) & (z+q.sign*f <= b), "box")
            r = q.sign*diff(f)[y, col]
            if abs(r-dv[y, col])-abs(r) == 2*U:
                hits.append((c, int(y), SIDES[col], F(int(r), U), F(int(dv[y, col]), U)))
        self.assertTrue(hits)
        print("sharp 2-tick edge witness", hits)


if __name__ == "__main__":
    unittest.main()
