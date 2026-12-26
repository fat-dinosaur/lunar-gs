"""Independent Cartesian checks of TA01. No offsets or calibrated scores exported."""
from fractions import Fraction as Q
from itertools import combinations
import json
import unittest

from analyze import DAYS, HERE, dataset, direct, read
from bounds import Form, Square, average, describe, outward, scalar


def solve_cartesian(lines, radius, diamond=False):
    """Direct rational intersections. No homogeneous scaling, prefix or caching."""
    def norm(x, y):
        return abs(x)+abs(y) if diamond else max(abs(x), abs(y))
    border = [(1, 1), (-1, -1), (1, -1), (-1, 1)] if diamond else [
        (0, 1), (1, 0), (0, -1), (-1, 0)]
    cuts = [(Q(u), Q(v), Q(radius)) for u, v in border]
    for _, c, a, b in lines:
        dual = max(abs(a), abs(b)) if diamond else abs(a)+abs(b)
        if dual and abs(c) <= radius*dual:
            cuts.append((Q(a), Q(b), Q(-c)))
    values = []
    for (a, b, c), (d, e, f) in combinations(cuts, 2):
        det = a*e-b*d
        if det:
            x, y = (c*e-b*f)/det, (a*f-d*c)/det
            if norm(x, y) <= radius:
                values.append(sum(w*abs(i+j*x+k*y) for w, i, j, k in lines))
    return min(values), max(values)


def cartesian_forms(tracks, mode):
    result = []
    for t in tracks:
        w = Q(1, len(t)*len(tracks))
        for pair, (k, x, _) in t:
            for method, sign in enumerate((w, -w)):
                z = pair[method]
                if mode == "affine":
                    a, b = k, x  # Use intercept and slope, not the endpoint representation.
                else:
                    def grad(plus, minus):
                        if mode == "mean":
                            return sum(v[plus]-v[minus] for v in pair)/40
                        return (z[plus]-z[minus])/20
                    a, b = grad(1, 5), grad(3, 7)
                result.append((sign, z[0], a, b))
    return result


class Toy(unittest.TestCase):
    def test_homogeneous_sign(self):
        f = Form([(1, 2, 1, 3), (-1, 3, 5, 2)])
        self.assertEqual(f.value(3, -4, 2), f.value(-3, 4, -2))
        self.assertEqual(f.value(3, -4, 2), -4)

    def test_square(self):
        # Interior zero, oblique edge crossing, repeated and constant lines.
        for t in range(-3, 4):
            lines = [(1, Q(1, 3), 1, 0), (1, Q(1, 5), 0, -1),
                     (1, 2*t, t+2, 3), (-1, 1, 1, -t),
                     (-1, 0, 0, 0), (1, 2, 0, 0), (-1, t, t, 2*t)]
            obj = Square(lines, 5)
            for r in [0, Q(2, 7), 1, Q(7, 3), 5]:
                self.assertEqual(obj.bounds(r), solve_cartesian(lines, r))

    def test_tie_is_not_reversal(self):
        # Two equal tracks of opposite sign. Independent zeros allow a reversal.
        a = [(1, 2, 1, 0), (-1, 1, 1, 0)]
        b = [(1, -2, 1, 0), (-1, -1, 1, 0)]
        both = scalar(a+b, 4)
        out = describe(both, (1, 4), True)
        self.assertEqual(out["tie"]["budget_mm"], [1999, 2000])
        self.assertEqual(out["reverse"]["status"], "never")
        self.assertEqual(average([scalar(v, 4)(2) for v in (a, b)]), (-1, 1))
        self.assertEqual(both(2), (0, 2))

    def test_sign_orientation(self):
        for sign in (-1, 1):
            fn = scalar([(sign, 0, 1, 0), (-sign, 1, 1, 0)], 3)
            r = describe(fn, (1, 3))
            self.assertEqual(r["tie"]["budget_mm"], [499, 500])
            self.assertEqual(r["reverse"]["budget_mm"], [500, 501])


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, _ = read()
        cls.tracks = {guard: [dataset(data[day], guard, False) for day in DAYS]
                      for guard in (False, True)}
        cls.cases = json.loads((HERE / "envelopes.json").read_text(encoding="utf-8"))["cases"]

    def test_affine_diamond_at_threshold(self):
        for guard, name in [(False, "point"), (True, "guard_point")]:
            item = self.cases[name]["trackwise"]["affine"]["reverse"]
            for key, tick in zip(("at_lower_m", "at_upper_m"), item["budget_mm"]):
                r = Q(tick, 1000)
                pair = average(solve_cartesian(cartesian_forms([t], "affine"), r, True)
                               for t in self.tracks[guard])
                self.assertEqual(outward(pair), item[key])

    def test_joint_slope_boxes(self):
        tracks = self.tracks[True]
        group = self.cases["guard_point"]["shared"]
        for kind in ("mean", "each"):
            exact = solve_cartesian(cartesian_forms(tracks, kind), 10)
            self.assertEqual(outward(exact), group["gradient_"+kind+"_all"]["bounds_m"]["10"])
            # A 10 m sample already escapes this entire linear box.
            self.assertLess(group["rings_all_m"]["10"][0], exact[0])

    def test_axis_and_rings(self):
        for guard, name in [(False, "point"), (True, "guard_point")]:
            tracks = self.tracks[guard]
            group = self.cases[name]["shared"]
            item = group["zero_all"]["reverse"]
            for key, tick in zip(("at_lower_m", "at_upper_m"), item["budget_mm"]):
                r = Q(tick, 1000)
                knots = {-r, r}
                for t in tracks:
                    knots.update(-v[0] for pair, _ in t for v in pair if abs(v[0]) <= r)
                def value(x):
                    return sum(sum(abs(a[0]+x)-abs(b[0]+x) for (a, b), _ in t)/len(t)
                               for t in tracks)/len(tracks)
                vals = [value(x) for x in knots]
                self.assertEqual(outward((min(vals), max(vals))), item[key])
            if guard:
                for r, i in (("10", 1), ("50", 9)):
                    vals = [direct(tracks, j) for j in range(i, i+8)]
                    self.assertEqual(outward((min(vals), max(vals))), group["rings_all_m"][r])

    def test_ray_crossings(self):
        # Use normalized segment coordinates rather than distance slopes.
        def limits(tracks, cap):
            values = []
            for j in range(1, 9):
                for i, k, left, size in ((0, j, 0, 10), (j, j+8, 10, 40)):
                    if cap < left:
                        continue
                    end = min(Q(1), (cap-left)/size)
                    knots = {Q(0), end}
                    row = []
                    for t in tracks:
                        for pair, _ in t:
                            for s, v in zip((1, -1), pair):
                                a, b = v[i], v[k]
                                row.append((Q(s, len(t)*len(tracks)), a, b))
                                if a != b and 0 < a/(a-b) < end:
                                    knots.add(a/(a-b))
                    for x in knots:
                        values.append(sum(w*abs((1-x)*a+x*b) for w, a, b in row))
            return min(values), max(values)
        data, _ = read()
        for name, dates in (("guard_point", DAYS), ("candidate_guard_edge", DAYS[1:])):
            tracks = [dataset(data[d], True, len(dates) == 2) for d in dates]
            case = self.cases[name]
            for shared in (False, True):
                result = (case["shared"]["rays_all"] if shared else case["trackwise"]["rays"])
                rev = result["reverse"]
                for side, tick in zip(("at_lower_m", "at_upper_m"), rev["budget_mm"]):
                    r = Q(tick, 1000)
                    got = limits(tracks, r) if shared else average(limits([t], r) for t in tracks)
                    self.assertEqual(outward(got), rev[side])

    def test_inclusions_and_signs(self):
        for case in self.cases.values():
            for obj in (case["shared"], case["trackwise"], *case["by_day"].values()):
                f = obj.get("base_m", case["base_m"])
                for record in obj.values():
                    if not isinstance(record, dict) or "bounds_m" not in record:
                        continue
                    prev = [f, f]
                    for t in sorted(record["bounds_m"], key=int):
                        lo, hi = record["bounds_m"][t]
                        self.assertTrue(lo <= prev[0] <= prev[1] <= hi)
                        prev = [lo, hi]
                    for kind in ("tie", "reverse"):
                        q = record[kind]
                        if q["status"] == "bracketed":
                            a, b = q["budget_mm"]
                            self.assertEqual(b-a, 1)
                            orient = lambda x: x[0] if f > 0 else -x[1]
                            p, s = (orient(q[k]) for k in ("at_lower_m", "at_upper_m"))
                            self.assertTrue(p > 0 >= s if kind == "tie" else p >= 0 > s)
                        else:
                            self.assertGreater(prev[0] if f > 0 else -prev[1], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
