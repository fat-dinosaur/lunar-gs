"""R382. Exact counterexamples and negative tests. No solver required."""
import math
import csv
import json
from pathlib import Path
import sys
from unittest import TestCase, main

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contrast import Q, model, assembly, exact_set, package, residual, binary, typed, cases
from capture import decode
from hull import LP, verify, certified, identity


def answers(rows, window=(0, 1)):
    return tuple(None if ans is None else ans.r*(1-2*i)
                 for i, (_, ans) in enumerate(exact_set(rows, window)))


class Boundaries(TestCase):
    def test_empty_and_unanswered(self):
        for rows in ([], [(1, 9, 0, 0)], [(2, 3, 0, 0), (4, 5, 0, 0)]):
            self.assertEqual(answers(rows), (None, None))
            self.assertTrue(package(rows, (0, 1)).unanswered)
        free = [(1, 9, 0, 1)]
        self.assertEqual(answers(free, (0, 0)), (None, None))
        self.assertEqual(answers(free, (1, 1)), (1, 9))
        self.assertTrue(package(free, (1, 1)).unanswered)
        fixed = [(1, 9, 1, 1)]
        self.assertEqual(answers(fixed, (0, Q(1, 2))), (None, None))
        self.assertFalse(package(fixed, (0, 0)).unanswered)

    def test_hidden_prefix_tie_reordering(self):
        rows = [(1, 1, 0, 0), (2, 2, 1, 1), (7, 12, Q(1, 3), 1)]
        self.assertEqual(answers(rows, (1, 1)), (2, 2))
        self.assertEqual(answers([(3, 3, 0, 1)]*4, (Q(1, 7),)*2), (3, 3))
        cross = [(1, 9, 1, 1), (4, 5, 1, 1)]
        self.assertEqual(answers(cross), (1, 5))
        self.assertNotEqual(package(cross, (0, 1))[0].order, package(cross, (0, 1))[1].order)

    def test_zero_and_fixed_mass(self):
        rows = [(1, 1, 0, 1), (6, 6, Q(1, 2), Q(1, 2))]
        self.assertEqual(answers(rows, (Q(3, 4),)*2), (Q(8, 3), Q(8, 3)))
        self.assertEqual(answers(rows), (1, 6))
        self.assertEqual(answers([(1, 1, 0, 0), (2, 3, 0, 1)]), (2, 3))

    def test_wrong_certificate(self):
        p = LP((Q(1), Q(2)), (Q(0), Q(3, 4)), (Q(1), Q(3, 4)), Q(7, 8), Q(7, 8))
        c = certified(p)
        for bad in (None, c._replace(r=c.r+1), c._replace(t=c.t+1), c._replace(k=c.k+1),
                    c._replace(delta=(0, 0)), c._replace(x=(Q(1), Q(0))), c._replace(v=-c.v)):
            with self.assertRaises(ValueError):
                verify(p, bad)
        self.assertEqual(identity(p, c, c.x, c.t)[0], c.r)

    def test_literal_and_binary(self):
        rows = [("1.0", "1.0", "0.1", "0.1")]
        ten = (Q(1, 10),)*2
        self.assertNotEqual(binary(.1), Q(1, 10))
        self.assertEqual(package(rows, ("0.1", "0.1")).minimum.coverage, ten[0])
        self.assertEqual(package(*typed(rows, ten, float)).minimum.coverage, binary(.1))
        self.assertIsNone(package(typed(rows, ten, float)[0], ten).minimum)
        depth = [("0.1", "0.1", 1, 1)]
        exact = package(depth, (0, 1))
        outer = package(depth, (0, 1), "float").outer
        self.assertGreater(binary(outer[0]), exact.minimum.D)
        self.assertLessEqual(binary(outer[0]), binary(.1))
        with self.assertRaises(ValueError):
            package(depth, (1, 1), "float")

    def test_tiny_and_near_unit(self):
        tiny = math.nextafter(0., 1.)
        high = math.nextafter(1., 0.)
        for data in ([(1., 2., tiny, tiny)], [(1., 1., high, high), (2., 3., tiny, 1.)],
                     [(1., 2., 0., 0.), (3., 4., 0., tiny)]):
            raw, bounds = typed(data, (0, 1), binary)
            low, hi = answers(raw, bounds)
            a, b = package(data, (0, 1), "float").outer
            self.assertTrue(binary(a) <= low <= hi <= binary(b))

    def test_one_layer_reciprocal(self):
        for alpha in (Q(3, 4), Q(7, 8), Q(7, 16)):
            p = model([(2, 2, alpha, alpha)], (alpha, alpha), 0)
            self.assertEqual(certified(p).r, 2)
            b = assembly(p)
            self.assertIsNone(certified(b))
            self.assertEqual(1-alpha/b.U, Q(1, 2**54))

    def test_large_representation_shift(self):
        q = Q(1, 2**52)
        p = model([(1, 1, 0, 1), (2, 2, 1-q, 1-q)], (1-q/2,)*2, 0)
        self.assertEqual(p.L, binary(p.L))
        c, b = certified(p), certified(assembly(p))
        self.assertEqual(c.x[0], 1/(2*p.L))
        self.assertEqual(b.t, 1+q)
        self.assertEqual(b.x[0], q)
        self.assertGreater(b.r-c.r, Q(49, 100))

    def test_capture_subclassification(self):
        with (HERE/"ledger.csv").open(encoding="ascii", newline="") as f:
            ledger = list(csv.DictReader(f))
        with (HERE/"points.csv").open(encoding="ascii", newline="") as f:
            points = list(csv.DictReader(f))
        source = cases()
        count = optimal = 0
        for row, point in zip(ledger, points, strict=True):
            if row["verdict"] != "within_exact":
                continue
            i, side = int(row["trial"]), int(row["high"])
            b = assembly(model(*source[i], side))
            _, x, t = decode(len(b.c), point["status"], point["binary64_be"])
            cert = certified(b)
            obj = sum(c*a for c, a in zip(b.c, x, strict=True))
            self.assertGreaterEqual(obj, cert.r)
            count += 1
            optimal += int(obj == cert.r)
        self.assertEqual((count, optimal), (164, 148))

    def test_direct_case_221(self):
        # Explicit primal construction + lower support, without solving a polygon.
        import itertools
        p = model(*cases()[221], 0)
        self.assertEqual(len(p.c), 16)
        record = json.loads((HERE/"proof.json").read_bytes())["largest"]
        for mode, q in (("O", p), ("B", assembly(p))):
            tail = math.prod(1-a for a in q.low[2:])
            a = [Q(7, 8), 1-8*(1-q.L)/tail, *q.low[2:]]
            self.assertTrue(all(l <= x <= h for x, l, h in zip(a, q.low, q.high)))
            rem = list(itertools.accumulate((1-x for x in a), initial=Q(1), func=lambda x,y:x*y))
            self.assertEqual(1-rem[-1], q.L)
            obj = sum(c*r*x for c, r, x in zip(q.c, rem, a))/q.L
            self.assertEqual(obj, Q(record["certificate_"+mode]["r"]))
            # Every feasible opacity sequence has first mass <=7/8. Remaining
            # depth in excess of z[1] per unit of final transmission is
            # minimized by setting all opacities from row 3 onwards to low.
            extra = sum((q.c[j]-q.c[1])*q.low[j]/math.prod(1-b for b in q.low[j:])
                        for j in range(2, len(a)))
            bound = q.c[1]+((q.c[0]-q.c[1])*q.high[0]+(1-q.L)*extra)/q.L
            self.assertEqual(obj, bound)
        t = Q(record["t"])
        self.assertEqual([Q(v) for v in record["x"]], [7*t/8, t/8+Q(1, 2**55)]+[0]*14)
        self.assertEqual(Q(record["residual_B"]["row"]), Q(1, 2**55))

    def test_large_residual_effect(self):
        q = Q(1, 2**24)
        p = model([(1, 1, 0, 1), (2, 2, 1-q, 1-q)], (1-q/2,)*2, 0)
        b = assembly(p)
        c = certified(b)
        self.assertLess(abs(certified(p).r-c.r), Q(1, 2**29))
        point = (Q(1), Q(0))
        res = residual(b, point, c.t)
        self.assertEqual(res["mass"]+res["t_bound"]+res["x_bound"], 0)
        self.assertTrue(0 < res["row"] < Q(3, 10**8))
        self.assertGreater(c.r-identity(b, c, point, c.t)[0], Q(49, 100))


if __name__ == "__main__":
    main(verbosity=2)
