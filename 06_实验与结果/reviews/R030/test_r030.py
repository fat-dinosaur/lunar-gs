"""仅内存人工测试。站数与权重层级按公开设计构造，其余几何和数值均虚构。"""
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json
import math
import unittest

import numpy as np

from aperture import EAST, SOUTH, RADIUS, STEP, clearance, integral, station_amplitudes
from pairs import Edge, dual_lower, overview, reduction, rows, split
from public_api import KEYS, ORBITS, SCHEMA, binding, encode, parse, public_bounds, sha
from rehearse import FULL, artificial, example_graph, mass_examples, mechanisms, spot, vec


def artificial_bytes():
    """219 个虚构站，174 站三帧，45 站两帧。42 个三束帧和 570 个两束帧。"""
    payload = {}
    ledger = dict(schema=SCHEMA, job={"fixture": "invented"}, records=[])
    job = ledger["job_sha256"] = sha(encode(ledger["job"]))
    orbit = {k: ORBITS[i % 8] for i, k in enumerate(KEYS)}
    counts = Counter(orbit.values())
    number = 0
    for i, k in enumerate(KEYS):
        n = 3 if i < 174 else 2
        spots, same = [], []
        for j in range(n):
            number += 1
            count = 3 if number <= 42 else 2
            labels = [f"mock_{number}_{p}" for p in range(1, count+1)]
            inv = 8*counts[orbit[k]]*n*math.comb(count, 2)
            for p, label in enumerate(labels):
                vector = vec(.1*p)
                common = dict(clearance_m=15., disc_m=vector, point_m=vector, disc_full=True, point_full=True)
                spots.append(dict(key=label, record=number, spot=p+1, es_m=[30.*p, 12.*j], common=common))
            for a, b in combinations(range(count), 2):
                same.append(dict(key_a=labels[a], key_b=labels[b], inv_weight=inv, bin15=6,
                                 baseline_m=30.*(b-a)))
        station = dict(key=k, site="invented_"+k, frames=n, orbit=orbit[k],
                       point_keys=[s["key"] for s in spots], same_edges=len(same))
        ident = binding(station, job)
        files = {f: dict(sha256="a"*64) for f in ("maps.npz", "pressure.npz")}
        rec = dict(binding=ident, signature=sha(encode(ident)), result=dict(status="ok"), files=files,
                   spots=spots, same_edges=same)
        payload[k] = encode(rec)
        ledger["records"].append(dict(key=k, site=station["site"], receipt_sha256=sha(payload[k]), status="ok"))
    return encode(ledger), payload


def edited(index, payload, change):
    j = json.loads(index)
    r = json.loads(payload["001"])
    change(r)
    r["signature"] = sha(encode(r["binding"]))
    p = dict(payload, **{"001": encode(r)})
    j["records"][0]["receipt_sha256"] = sha(p["001"])
    return encode(j), p


def affine_abs(t):
    r = RADIUS
    if abs(t) >= r:
        return abs(t)
    chord = math.sqrt(r*r-t*t)
    area = r*r*math.acos(t/r)-t*chord
    return t+2*(2*chord**3/3-t*area)/(math.pi*r*r)


class Geometry(unittest.TestCase):
    def test_subpixel(self):
        for center in ((0., 0.), (1.25, -2.083), (-51.625, 37.75), (77.001, -36.5)):
            for theta in (0., .81, -1.3):
                x = (EAST-center[0])*math.cos(theta)+(SOUTH-center[1])*math.sin(theta)
                for t in (-3., -2.49999, -.42, 0., .37, 2.49, 4.):
                    a = integral(x-t, FULL, center)
                    self.assertAlmostEqual(a.signed, -t, places=10)
                    self.assertAlmostEqual(a.amplitude, affine_abs(t), places=10)
                    self.assertLessEqual(a.lower, a.amplitude)
                    self.assertLessEqual(a.amplitude, a.upper)

    def test_tangent_and_gap(self):
        bad = FULL.copy()
        bad[64, 67] = False
        self.assertEqual(clearance(bad, (.5, 0)), 2.5)
        self.assertIsNone(integral(EAST, bad, (.5, 0)))
        self.assertIsNotNone(integral(EAST, bad, (.49999, 0)))
        self.assertIsNone(integral(EAST, FULL, (93.5, 0)))
        self.assertIsNone(integral(EAST, ~FULL, (.1, .1)))

    def test_dual_random_fields(self):
        rng = np.random.default_rng(3005)
        for _ in range(45):
            x, y = rng.uniform(-70, 70, 2)
            z = rng.normal(size=FULL.shape)
            a = integral(z, FULL, (x, y))
            j, i = x/STEP+64, y/STEP+64
            c, r = int(j), int(i)
            u, v = j-c, i-r
            val = ((1-max(u, v))*z[r, c]+min(u, v)*z[r+1, c+1]
                   +max(u-v, 0)*z[r, c+1]+max(v-u, 0)*z[r+1, c])
            bound = dual_lower((x, y), val, a.signed)
            self.assertTrue(abs(a.signed) <= bound <= a.amplitude+1e-10)
            reverse = integral(-z, FULL, (x, y))
            self.assertAlmostEqual(a.amplitude, reverse.amplitude, places=10)

    def test_examples(self):
        examples = {x["example"]: x for x in mechanisms()}
        self.assertAlmostEqual(examples["pure_ramps"]["A"], 4/math.pi)
        self.assertGreater(examples["center_only"]["A_lower"], examples["center_only"]["C"])
        self.assertEqual(examples["disk_only"]["D_point"], 0.)
        self.assertGreater(examples["disk_only"]["D"], .88)
        self.assertGreater(examples["reversal"]["signed"], 0.)
        self.assertLess(examples["reversal"]["t_b"]-examples["reversal"]["t_a"], 0.)
        for k in ("d_a", "d_b", "t_a", "t_b", "C", "D"):
            self.assertEqual(examples["constant_quarter"][k], examples["hidden_ramps"][k])
        self.assertNotEqual(examples["constant_quarter"]["A"], examples["hidden_ramps"]["A"])
        self.assertIsNone(examples["missing_a"]["D"])

    def test_signed_map_check(self):
        beams, h, _, mask = artificial("flat", 1., -1.)
        with self.assertRaises(ValueError):
            station_amplitudes(beams, h, ~mask, "inverse")
        with self.assertRaises(ValueError):
            station_amplitudes(beams, dict(h, gs=h["gs"]+.01), mask, "inverse")


class Bounds(unittest.TestCase):
    def test_shared_cycle_all_weights(self):
        records = example_graph()
        rng = np.random.default_rng(3006)
        for _ in range(100):
            w = rng.uniform(0, 3, len(records))
            w[rng.integers(len(w))] = 0.
            cap = reduction(records, w)["D"]
            g, b = {}, {}
            for r in records:
                g[r["a"]], g[r["b"]] = r["d_a"], r["d_b"]
                b[r["a"]], b[r["b"]] = 0., 0.

            def gap(y):
                def loss(p, r):
                    a, z = r["a"], r["b"]
                    return abs((p[z]-p[a])-(y[z]-y[a]))
                return math.fsum(v*(loss(b, r)-loss(g, r)) for r, v in zip(records, w))
            self.assertAlmostEqual(gap(g), cap)
            self.assertAlmostEqual(gap(b), -cap)
            self.assertLessEqual(abs(gap({k: rng.normal() for k in g})), cap+1e-12)
        self.assertEqual(reduction(records, [0.]*len(records))["D"], 0.)
        with self.assertRaises(ValueError):
            reduction(records, [-1.]*len(records))

    def test_masses(self):
        a, b, c, d, z = mass_examples()
        self.assertEqual((a["rank"], a["redundant"], a["full_D"]), (3, 1, 1.25))
        self.assertEqual((b["mass"], b["fixed_D"], b["conditional_D"], b["equal_orbit_D"]),
                         ("3/4", 1., 4/3, 1.5))
        self.assertEqual((c["mass"], c["conditional_D"]), ("5/8", .8))
        self.assertIsNone(d["equal_orbit_D"])
        self.assertIsNone(z["conditional_D"])
        self.assertEqual(z["fixed_D"], 0.)
        self.assertTrue(all(t["full_D"] is None for t in (b, c, d, z)))

    def test_move_and_sign(self):
        for a in (-2., 0., .05, 1.):
            for b in (-2., 0., .05, 1.):
                s = split(a, b, 2., 2.)
                self.assertAlmostEqual(s["A"]-s["D"], s["disc_loss"]+s["move_loss"])
                self.assertEqual(s["move_loss"] > 0, a*b > 0)
                self.assertAlmostEqual(s["signed"], -split(b, a)["signed"])
        self.assertIsNone(split(0., 1.)["A"])
        self.assertIsNone(overview(example_graph((1, 2, 3, 4)), (1, 2))["conditional"])
        with self.assertRaises(ValueError):
            split(1., .5, .9, .6)

    def test_edge_roles(self):
        a, b = spot(1, (-20., 0.), 1., 1.), spot(2, (20., 0.), 2., 2.)
        e = Edge(a.key, b.key, 1, 6)
        for item in (replace(b, frame=2), replace(b, site="other"), replace(b, spot=1),
                     replace(b, disc=(None,)*6)):
            with self.assertRaises(ValueError):
                rows([a, item], [e])
        with self.assertRaises(ValueError):
            rows([a, b], [e, e])


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index, cls.payload = artificial_bytes()

    def test_full_shape(self):
        estimates = public_bounds(self.index, self.payload, sha(self.index))
        self.assertEqual(len(estimates), 5)
        t = estimates["inverse"]["totals"]
        self.assertEqual((t["n"], t["usable"], t["active_mass"]), (696, 696, "1"))
        self.assertEqual((t["active_graph"]["rank"], t["active_graph"]["redundant"]), (654, 42))
        self.assertIsNone(t["conditional"]["A"])
        self.assertIsNotNone(t["conditional"]["A_lower"])
        self.assertAlmostEqual(t["full_cap_m"], t["equal_orbit_conditional"]["D"])

    def test_bad_index(self):
        with self.assertRaises(ValueError):
            parse(self.index, self.payload, "0"*64)
        with self.assertRaises(ValueError):
            parse(self.index, {**self.payload, "001": self.payload["002"]}, sha(self.index))

    def test_resigned_mutations(self):
        for edit in (lambda r: r["binding"].update(role="training"),
                     lambda r: r["binding"]["methods"].reverse(),
                     lambda r: r["same_edges"][0].update(inv_weight=7),
                     lambda r: r["same_edges"][0].update(key_b="invalid"),
                     lambda r: r["spots"][0]["common"].update(disc_m=[0., 1.]),
                     lambda r: r["spots"][0]["common"].update(clearance_m=2.5),
                     lambda r: r["spots"].reverse()):
            index, data = edited(self.index, self.payload, edit)
            with self.assertRaises(ValueError):
                parse(index, data, sha(index))


if __name__ == "__main__":
    unittest.main(verbosity=2)
