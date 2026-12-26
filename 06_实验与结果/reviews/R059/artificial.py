"""A fictitious 64-group scoring exercise. No simulations of real algorithm performance."""
import csv
import io
from itertools import product
import json
from math import inf, nextafter
import unittest

import review as r
from public_check import differences, read_votes, surface
from chord_review import Q, independent, root_bracket


def make(g, c, m, *, interval=None, raw_x=None):
    d = r.SHIFT64[c//2 % 6]/64
    sign = 1 if d > 0 else -1
    lev = r.TYPES[c//12]
    row = dict(key=f"{1+144*g+2*c+(m==8):04d}", group=g, case=c, m=m, level=lev,
               eps=2**(-10 if c % 2 else -28), d=d)
    if lev == "flat":
        endpoints = [(-.5, .5)]*3
    elif interval is not None:
        endpoints = [interval]*3
    elif m == 4:
        endpoints = [(d, d)]*3
    elif g < 48:
        a, b = sorted((d-sign/128, d+3*sign/128))
        endpoints = [(a, b+1/32), (a-1/32, b), (a-1/32, b+1/32)]
    else:
        endpoints = [(-.5, .5)]*3
    l, h = max(a for a, _ in endpoints), min(b for _, b in endpoints)
    for key, (u, v) in zip(r.BOXES, (*endpoints, (l, h)), strict=True):
        row[key+"_lo"], row[key+"_hi"] = u, v
    near = max(l, min(0., h))
    row.update(near=near, mid=.5*(l+h))
    for name in r.ALGORITHMS:
        x, status = (d if name == "gs_fit" and g < 47 else 0.), "ok"
        if raw_x is not None:
            x = raw_x
        if lev == "flat":
            x, status = 0., "flat"
        elif lev == "weak" and name in ("direct", "spline", "gs_box", "bspline_fit"):
            x, status = 0., {"direct": "weak_gradient", "spline": "ambiguous",
                             "gs_box": "numerical_failure", "bspline_fit": "collocation_failed"}[name]
        row[name+"_status"], row[name] = status, x
        row[name+"_p"] = min(max(x, l), h)
        for mult in (1, 2):
            lo, hi = sorted((0., mult*near))
            row[f"{name}_s{mult}"] = min(max(x, lo), hi)
    return {k: str(x) for k, x in row.items()}


def table(groups):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=r.HEADER, lineterminator="\n")
    writer.writeheader()
    for g, c, m in product(range(groups), range(72), (4, 8)):
        writer.writerow(make(g, c, m))
    buf.seek(0)
    return buf


def exercise():
    value, groups, info = r.analyze(table(64), formal=True)
    r.require(value["n"] == 9216 and len(value["strata"]) == 30, "population")
    r.require(value["votes"] == {"H1": 48, "H2": 48, "H3": 47}, "engineered vote totals")
    r.require(value["passed"] == {"H1": True, "H2": True, "H3": False}, "majority boundary")
    r.require(len(groups) == 64 and info["dual_columns_verified"] is False, "group count")
    for layer in value["strata"].values():
        r.require(len(layer["estimate"]) == 34 and len(layer["status"]) == 8
                  and len(layer["intervals"]) == 4, "stratum completeness")
        for status in layer["status"].values():
            r.require(sum(status.values()) == layer["n"], "status mass")
    for layer in info["guards"].values():
        for stage in layer.values():
            r.require(stage["worse"] == 0, "guard count")
    base = value["strata"]["all"]
    r.require(base["zero_mae"] == 11/64 and base["status"]["direct"]["flat"] == 1536
              and base["status"]["direct"]["weak_gradient"] == 1536, "state totals")
    r.require(value["nested"] == dict(n=4608, combined_width=1/6, short_improves_long=3840),
              "paired diagnostics")
    return dict(scope="synthetic table arithmetic only, no official scores", groups=len(groups), n=value["n"],
                layers=len(value["strata"]), designed_votes=value["votes"], guards_all=info["guards"]["all"],
                all_status=base["status"], nested=value["nested"])


class Artificial(unittest.TestCase):
    def test_population_and_votes(self):
        exercise()

    def test_boundary(self):
        U = r.U
        floor = 24*U//1000
        over = floor+1
        def select(n=18, w=3*U, e=24*11*U//128-1, gain=None, saving=None):
            return r.decision(n, w, e, gain or [over]*3, saving or [over]*5)
        self.assertEqual(select(), (True, True, True))
        self.assertFalse(select(17)[0])
        self.assertFalse(select(w=3*U+1)[0])
        self.assertFalse(select(e=24*11*U//128)[0])
        for i in range(3):
            gains = [over]*3
            gains[i] = floor
            self.assertFalse(select(gain=gains)[1])
        for i in range(5):
            deltas = [over]*5
            deltas[i] = floor
            self.assertFalse(select(saving=deltas)[2])
        lo, hi = nextafter(.001, 0.), .001
        self.assertLess(1000*r.lift(lo), U)
        self.assertGreater(1000*r.lift(hi), U)
        self.assertFalse(select(gain=[24*r.lift(lo)]*3)[1])
        self.assertTrue(select(saving=[24*r.lift(hi)]*5)[2])
        self.assertEqual(r.lift(nextafter(0., inf)), 1)

    def test_true_h1_equality(self):
        rows = []
        for c in range(1, 48, 2):
            d = r.SHIFT64[c//2 % 6]/64
            rows.append(r.validate(make(0, c, 8, interval=tuple(sorted((d/2, d)))), 0, c, 8))
        record, margin = r.group_score(0, rows)
        self.assertEqual(record["near_mae"], 11/128)
        self.assertEqual((margin["near_strict"], record["H1"]), ("0", 0))

    def test_tie_and_negative(self):
        for c in (4, 6):
            d = r.SHIFT64[c//2 % 6]/64
            p = r.validate(make(0, c, 4, raw_x=4*d), 0, c, 4)
            self.assertEqual(p["gs_fit_s2"], 2*p["d"])
            self.assertEqual(r.safeguards([p])["gs_fit_s2"]["tie"], 1)
            q = r.validate(make(0, c, 8, interval=(-.5, .5), raw_x=-4*d), 0, c, 8)
            self.assertTrue(abs(q["direct_p"]-q["d"]) > abs(q["d"]))
            self.assertEqual(q["direct_s2"], 0)

    def test_direction_at_zero(self):
        p = r.validate(make(0, 3, 8, interval=(0., .125), raw_x=-.5), 0, 3, 8)
        self.assertEqual(p["near"], 0)
        self.assertEqual(r.chunk([p])["intervals"]["joint"]["directions"], 0)

    def test_subnormal_direction(self):
        tiny = nextafter(0., -inf)
        q = r.validate(make(0, 3, 8, raw_x=tiny), 0, 3, 8)
        self.assertFalse(tiny/64 < 0)
        met = r.chunk([q])["estimate"]["direct"]
        self.assertEqual((met["opposite"], met["worse_than_zero"]), (1, 1))

    def test_row_rejections(self):
        row = make(0, 3, 8)
        for key, wrong in (("near", "0"), ("dual_lo", ".02"), ("joint_hi", ".125"),
                           ("direct_p", "0"), ("gs_fit_s1", "0"), ("gs_fit_s2", ".4"),
                           ("gs_fit", "nan"), ("d", "0"), ("eps", "inf"), ("m", "4"),
                           ("direct_status", "ambiguous"), ("gs_fit_status", "numerical_failure"),
                           ("spline_status", "flat"), ("cone_lo", "0.0000000000001"),
                           ("chord_hi", "-.25"), ("mid", ".0")):
            with self.subTest(field=key), self.assertRaises(ValueError):
                r.validate({**row, key: wrong}, 0, 3, 8)
        flat = make(0, 63, 4)
        with self.assertRaisesRegex(ValueError, "flat area"):
            r.validate({**flat, "dual_hi": ".25"}, 0, 63, 4)

    def test_table_rejections(self):
        lines = table(1).readlines()
        for data in (lines[:-1], lines+[lines[-1]], lines[:2]+lines[1:],
                     [lines[0], lines[2], lines[1], *lines[3:]],
                     [lines[0].replace("joint_lo", "dual_lo"), *lines[1:]]):
            with self.assertRaises(ValueError):
                r.population(data, 1)
        changed = lines.copy()
        # A single negative zero in the repeated flat observations is numerically equal
        # but should not be identical in the serialized prediction fields.
        cells = changed[125].strip().split(",")
        cells[r.HEADER.index("direct_s1")] = "-0.0"
        changed[125] = ",".join(cells)+"\n"
        with self.assertRaisesRegex(ValueError, "flat outputs differ"):
            r.population(changed, 1)
        with self.assertRaisesRegex(ValueError, "formal denominator"):
            r.analyze([], 63, formal=True)

    def test_quadratic(self):
        # Repeated root 1/4, near-exterior root, and a negative discriminant.
        self.assertEqual(root_bracket(16, -8, 1, 0, Q//2), (Q//4, Q//4))
        self.assertIsNone(root_bracket(1, 0, 1, 0, Q//2))
        self.assertEqual(root_bracket(4*Q*Q, 4*Q, 1, 0, Q//2), (0, 0))
        self.assertIsNone(root_bracket(Q*Q, 2*Q, 1, 0, Q//2))
        self.assertRaises(ValueError, independent, [0.]*9, [1.]*9, 2**-10)
        eps = 2**-10
        self.assertEqual(independent([.5-eps]*9, [.5+eps]*9, eps), (-.5, .5))

    def test_public_locks_and_chords(self):
        self.assertEqual(surface()["chord"]["constructed"], 648)

    def test_report_comparison(self):
        value, groups, _ = r.analyze(table(1), 1)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=r.VOTES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(groups)
        stream.seek(0)
        self.assertEqual(differences(groups, read_votes(stream))["differences"], 0)
        altered = json.loads(json.dumps(value))
        altered["strata"]["primary"]["estimate"]["direct"]["opposite"] += 1
        self.assertEqual(differences(value, altered)["first"][0]["path"],
                         "/strata/primary/estimate/direct/opposite")


if __name__ == "__main__":
    unittest.main(verbosity=2)
