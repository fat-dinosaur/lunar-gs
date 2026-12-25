"""Exact regressions, budget checks and counterexamples; no file outside this directory."""
from fractions import Fraction as F
import csv
import json
from itertools import permutations
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from api import problem, pixel_view, certify, replay
from check import HERE, unpack, verify, summary, classify, dual, leaf, union
from capacity import strengthened
from feedback import propagated
from model import Model, Instance, valid_point
from scenes import suite


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.instances = {c.name: c for c, _ in suite()}
        cls.base, cls.cap, cls.two = map(read, ("proofs", "capacity_proofs", "second_proofs"))

    def test_registered_enumeration(self):
        checks = 0
        for name, encoded in self.base.items():
            m = Model(self.instances[name])
            result = verify(m, unpack(encoded))
            self.assertEqual(summary(result), read("bounds")[name])
            if "enum" in result["bounds"]:
                checks += 1
                self.assertEqual(result["bounds"]["enum"], result["inner"])
                self.assertEqual(result["bounds"]["branch"], result["inner"])
        self.assertEqual(checks, 7)

    def test_unpruned(self):
        for name, encoded in read("unpruned").items():
            m = Model(self.instances[name])
            seq = [o for o in permutations(range(7)) if o.index(1)<o.index(2)<o.index(3)
                   and o.index(4)<o.index(5)<o.index(6)]
            self.assertEqual(len(seq), 140)
            for sign, leaves, point in zip((1, -1), unpack(encoded), read("bounds")[name]["attained"], strict=True):
                c = tuple(sign*a for a in m.objective())
                v = union(leaf(m, c, p, order=o) for p, o in zip(leaves, seq, strict=True))
                self.assertEqual(None if v is None else str(sign*v), point)

    def test_two_pass(self):
        for name, case in self.instances.items():
            v1 = verify(strengthened(case), unpack(self.cap[name]))
            self.assertEqual(summary(v1), read("capacity_bounds")[name])
            m = propagated(case, self.cap[name])
            if m is None:
                self.assertEqual(name, "flip32")
                continue
            cert = unpack(self.two[name])
            v = verify(m, cert)
            self.assertEqual(summary(v), read("second_bounds")[name])
            if name in ("AB2", "AB3", "edge32", "edge64", "third32", "wide32", "bars32"):
                self.assertEqual(v["bounds"]["twice"], v["inner"])
            if name == "flip2":
                self.assertEqual(v["status"], "unresolved")

    def test_registered_main(self):
        case = self.instances["edge32"]
        v = verify(Model(case), unpack(self.base["edge32"]))
        self.assertEqual(v["bounds"]["core"], (F(37, 100), F(3, 5)))
        self.assertEqual(classify(v, F(), F(1, 2), "core"), "strict")
        self.assertEqual(v["bounds"]["core"][0]-F(1, 4), F(3, 25))

    def test_risk_labels(self):
        v = verify(Model(self.instances["AB2"]), unpack(self.base["AB2"]))
        self.assertEqual(classify(v, F(), F(1, 2)), "strict")
        self.assertEqual(classify(v, F(), F(1)), "reversible")
        self.assertEqual(classify(v, F(), F(4, 5)), "tie_possible")
        self.assertEqual(classify(v, F(), F(21, 25)), "reversible")
        w = verify(Model(self.instances["AB3"]), unpack(self.base["AB3"]))
        self.assertEqual(classify(w, F(), F(21, 25)), "strict")

    def test_dual_sign_and_residual(self):
        a = [({0: F(-1)}, F(-1, 3))]
        box = [(F(-2), F(2))]
        with self.assertRaises(ValueError):
            dual(a, box, [F(1)], [(0, "1")])
        self.assertEqual(dual(a, box, [F(1)], [(0, "-1")]), F(1, 3))
        self.assertLess(dual(a, box, [F(1)], [(0, "-99/100")]), F(1, 3))

    def test_no_false_empty(self):
        m = Model(self.instances["AB2"])
        with self.assertRaises(ValueError):
            leaf(m, m.objective(), {"empty": True, "dual": []})
        cert = unpack(self.base["AB2"])
        cert["witnesses"][0][0] = "-2"
        with self.assertRaises(ValueError):
            verify(m, cert)
        with self.assertRaises(ValueError):
            short = unpack(self.base["AB2"])
            short["proof"]["enum"][0]["orders"].pop()
            verify(m, short)

    def test_failed_solver_is_not_empty(self):
        from solver import Search
        m = Model(self.instances["AB2"])
        with patch("solver.suggest", return_value=SimpleNamespace(status=2, success=False)):
            s = Search(m)
            cert = {"proof": {"risk": [s.branch(k, 1) for k in (1, -1)]}, "witnesses": []}
            v = verify(m, cert)
            self.assertEqual(v["status"], "unresolved")
            self.assertEqual(v["bounds"]["risk"], (-1, 1))

    def test_budget(self):
        from solver import Search
        for limit in (1, 2, 3, 5):
            m = Model(self.instances["AB3"])
            s = Search(m)
            root = s.branch(1, limit)
            self.assertLessEqual(s.count["nodes"], limit)
            self.assertLessEqual(verify(m, {"proof": {"r": [root, {"dual": []}]},
                                            "witnesses": []})["bounds"]["r"][0], F(43, 100))

    def test_user_api(self):
        means = [(0, F(1, 100)), (F(99, 100), 1)]
        views = [pixel_view(0, (0, 0), [-2, 0, 2], means),
                 pixel_view(1, (-F(1, 20), F(1, 20)), [F(k, 2) for k in (-5, -1, 3)], means)]
        for queries, expected in (([(0, 1, 0, F(1, 2))], F(3, 20)),
                                   ([(F(2*k, 5), F(1, 3), 0, F(1, 2)) for k in (-1, 0, 1)], F(1, 60))):
            inst = problem(views, F(1, 2), 1, queries)
            ans, proof = certify(inst, queries, nodes=0)
            self.assertEqual(ans, replay(inst, queries, proof))
            self.assertEqual(ans["action"], "strict")
            self.assertEqual(ans["risk_outer"][0], expected)
            proof["objective"]["witnesses"].clear()
            self.assertEqual(replay(inst, queries, proof)["action"], "unresolved")
        self.assertRaises(ValueError, problem, views, .5, 1, queries)
        self.assertRaises(ValueError, Model, problem(views, 1, 1, queries))
        self.assertEqual(certify(problem(views, 0, 1, queries), queries, nodes=0)[0]["action"], "strict")

    def test_affine_potential(self):
        from planes import potential, affine_point
        self.assertIsNone(potential(2, [(0,1,F(-1,3)),(1,0,F(1,4))]))
        v = potential(2, [(0,1,F(-1,3)),(1,0,F(1,3))])
        self.assertEqual(v[1]-v[0], -F(1,3))
        m = Model(self.instances["edge32"])
        self.assertIsNone(affine_point(m, F(0), F(0), [F(0)]*2))
        self.assertTrue(valid_point(m, affine_point(m, F(1,2), F(), [F()]*2)))

    def test_augmented_witness_only(self):
        from planes import augment
        from decide import items
        orig, updated = read("decisions"), read("affine")
        targets = {"third32_21/25": "strict", "bars32_1/2": "strict",
                   "flip2_1/2": "unresolved", "mix32_1/2": "reversible"}
        for label, case, qs in items():
            if label not in targets:
                continue
            cert = unpack(orig[label])
            new, _, _ = augment(case, qs, cert)
            self.assertEqual(cert["anchor"], new["anchor"])
            self.assertEqual(cert["objective"]["proof"], new["objective"]["proof"])
            self.assertEqual(new["objective"]["witnesses"], unpack(updated[label]))
            self.assertEqual(replay(case, qs, new)["action"], targets[label])

    def test_random_log(self):
        with (HERE/"random.csv").open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 120)
        self.assertTrue(all(F(r["outer_lo"]) <= F(r["anchor"]) <= F(r["outer_hi"]) for r in records))


if __name__ == "__main__":
    unittest.main(verbosity=2)
