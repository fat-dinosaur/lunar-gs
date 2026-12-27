"""R140. In-memory mutations and an independent binary64 path for main comparisons."""
import csv
from fractions import Fraction as F
import io
import json
import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import source as src
import score


def read_table(name):
    with (src.HERE/(name+".csv")).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def pick(rows, **match):
    row, = [r for r in rows if all(r[k] == str(v) for k, v in match.items())]
    return row


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = (src.ARCHIVE/"A.csv").read_bytes()
        cls.A = list(csv.DictReader(io.StringIO(cls.data.decode("ascii"))))
        cls.manifest = json.loads((src.ARCHIVE/"A.json").read_bytes())

    def test_raw_words(self):
        truth = [0.8549953891936934, 1.9675456551244574, 1.092881254632807,
                 1.398775671999137, 1.2357363887558073, 1.2619618263343781,
                 1.9381811071371642, 1.089878486449263]
        for g, z in enumerate(truth):
            self.assertEqual(src.facts(g)["P_m"], z)
        with self.assertRaises(ValueError):
            src.facts(8)

    def test_manifest_and_physical_order(self):
        raw = self.data
        src.check_manifest(raw, self.manifest)
        with self.assertRaises(ValueError):
            src.check_manifest(raw+b"\n", self.manifest)
        lines = raw.splitlines(keepends=True)
        lines[1], lines[2] = lines[2], lines[1]
        shuffled = b"".join(lines)
        # A recomputed whole-table hash cannot repair the original shard chain.
        with self.assertRaisesRegex(ValueError, "group sha"):
            src.check_manifest(shuffled, dict(self.manifest, table_sha256=src.digest(shuffled)))
        lines[1] = lines[2]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            src.decode(b"".join(lines))
        with self.assertRaisesRegex(ValueError, "missing"):
            src.decode(b"".join(lines[:1]+lines[2:]))

    def test_mutate_fields(self):
        original = self.A[6]  # first transport
        self.assertEqual(original["method"], "transport")
        for bad in [dict(depth="nan"), dict(edge="1"), dict(index="0", depth="-0.99", edge="1"),
                    dict(index="33"), dict(depth="0.8124999999999999"),
                    dict(normal="2e-10"), dict(out="0.0002"), dict(sse="0.01"),
                    dict(variant="wrong"), dict(sub="3"), dict(reg="0.0001"),
                    dict(curve_sha="123"), dict(group="8")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                src.parse(8, dict(original, **bad))
        _, r = src.parse(8, dict(original, depth="0.8125"))
        self.assertEqual(r.discrete, F(7, 8))
        self.assertEqual(r.d-r.discrete, F(-1, 16))
        with self.assertRaises(ValueError):
            src.parse(2, dict(self.A[0], index="8"))
        with self.assertRaises(ValueError):
            src.parse(3, dict(self.A[1], sse="0.0"))
        with self.assertRaisesRegex(ValueError, "input mismatch"):
            src.decode(self.data.replace(original["image_sha"].encode(), b"0"*64, 1))

    def test_pair_by_independent_loop(self):
        # Re-evaluate without src.Case, Audit, the fractional scoring code or raw-word formula.
        import numpy as np
        effects = read_table("effects")
        groups = read_table("groups")
        avg = lambda a: math.fsum(a)/len(a)
        for world in "PMF":
            for ref in ("splat", "height"):
                cluster = []
                for g in range(8):
                    target = (np.random.Generator(np.random.PCG64([29, g, 1])).uniform(.8, 2.4)
                              if world == "P" else 0.)
                    subset = [d for d in self.A if d["group"] == str(g) and d["world"] == world
                              and d["variant"] == "base"]
                    def values(method):
                        return {r["image_sha"]+r["rotate"]: abs(float(r["depth"])-target)
                                for r in subset if r["method"] == method}
                    x, y = values(ref), values("transport")
                    self.assertEqual(len(x), 8)
                    self.assertEqual(x.keys(), y.keys())
                    gain = avg([x[k]-y[k] for k in x])
                    cluster.append(gain)
                    row = pick(groups, variant="base", groups="0-7", group=g,
                               world=world, ref=ref)
                    self.assertAlmostEqual(gain, float(row["gain"]), delta=1e-15)
                for label, vals in (("0-7", cluster), ("1-7", cluster[1:])):
                    row = pick(effects, variant="base", groups=label, world=world,
                               ref=ref, layer="all")
                    self.assertAlmostEqual(avg(vals), float(row["gain"]), delta=1e-15)
                    self.assertEqual(sum(x > 0 for x in vals), int(row["group_win"]))

    def test_inverse_cases(self):
        ex = read_table("examples")
        self.assertEqual(len(ex), 85)
        total = {k: 0 for k in ("splat", "height")}
        for row in ex:
            a, b = (self.A[int(row[name])-2] for name in ("t_line", "ref_line"))
            self.assertEqual((a["method"], b["method"]), ("transport", row["ref"]))
            for k in ("image_sha", "world", "law", "noise", "group", "rotate", "variant"):
                self.assertEqual(a[k], b[k])
            q = float(row["truth_m"])
            self.assertEqual(a["variant"], "base")
            self.assertGreater(float(b["sse"])-float(a["sse"]), 1e-12)
            self.assertGreater(abs(float(a["depth"])-q), abs(float(b["depth"])-q))
            if row["all_four"] == "1":
                self.assertGreater(float(b["loss"])-float(a["loss"]), 1e-12)
                self.assertGreater(abs(int(a["index"])/8-1-q), abs(int(b["index"])/8-1-q))
                self.assertEqual(a["group"], "6")
                total[row["ref"]] += 1
        self.assertEqual(total, dict(splat=1, height=1))

    def test_paired_world_and_reuse(self):
        a = read_table("worlds")
        tr = pick(a, variant="base", groups="0-7", rotate="both", method="transport")
        self.assertEqual((tr["P_above_both"], tr["M_deeper_F"]), ("64", "53"))
        wrong = pick(a, variant="wrong", groups="0-3", rotate="both", method="transport")
        self.assertEqual(wrong["P_above_both"], "20")
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            score.clusters(src.cells(range(2), "P")[:-1], [1]*15)
        audit = score.Audit()
        wrong = [c for c in src.cells(range(4), "P")
                 if audit.abs[c, "wrong", "transport"] > audit.abs[c, "base", "transport"]]
        self.assertEqual(len(wrong), 32)
        for c in src.cells(range(8), "MF"):
            base = audit.rows[c, "base", "transport"]
            alt = audit.rows[c._replace(rotate=1-c.rotate), "base", "transport"]
            self.assertEqual(base.ix, 8)
            self.assertEqual(base.image, alt.image)
            self.assertNotEqual(base.d, alt.d)
            self.assertLess(abs(base.sse-audit.rows[c, "base", "splat"].sse), F(1, 10**16))

    def test_fixed_winner_and_boundary(self):
        a = score.Audit()
        conditions = src.cells(range(8), "P")
        def row(c, m):
            return a.rows[c, "base", m]
        fixed = [c for c in conditions if row(c, "transport").ix == row(c, "splat").ix]
        gains = [a.abs[c, "base", "splat"]-a.abs[c, "base", "transport"] for c in fixed]
        self.assertEqual((len(fixed), sum(x > 0 for x in gains)), (61, 55))
        self.assertEqual(score.txt(score.mean(gains)), "0.010000701264344")
        self.assertEqual(score.txt(sum(gains)/64), "0.009531918392577")
        for method, mm in (("corr", (101.753, 1599.304)), ("height_geom", (115.164, 1632.755)),
                           ("splat_geom", (117.047, 1630.835))):
            for j in (0, 1):
                selected = [c for c in conditions if c.rotate == j]
                self.assertEqual(sum(row(c, method).edge for c in selected), j*20)
                mae = score.mean(a.abs[c, "base", method] for c in selected)
                self.assertAlmostEqual(float(1000*mae), mm[j], delta=.0005)
        gaps = [row(c, "transport").d-max(row(c._replace(world=w), "transport").d
                                        for w in "MF") for c in conditions]
        self.assertEqual(score.txt(min(gaps)), "0.801208223595320")
        poses = [abs(row(c, "transport").d-row(c, "ray_light").d)
                 for c in src.cells(range(8))]
        self.assertEqual(score.txt(max(poses)), "0.000014157193383")

    def test_report_values(self):
        from decimal import Decimal as D
        from collections import defaultdict
        doc = (src.HERE/"README.md").read_text("utf-8")
        tables, n = defaultdict(list), 0
        for line in doc.splitlines():
            if line.startswith("## "):
                n = int(line[3])
            if line.startswith("|"):
                tables[n].append([s.strip().replace("−", "-").replace("**", "")
                                  for s in line.strip("|").split("|")])
        methods, effects = read_table("methods"), read_table("effects")
        lookup = {"T": "transport", "S": "splat", "H": "height"}

        def mm(row, key):
            return round(D(row[key])*1000, 3)

        for r in tables[1][2:10]:
            m = r[0].split(chr(96))[1]
            a = [pick(methods, groups="0-7", variant="base", method=m, world=w) for w in "PMF"]
            self.assertEqual([mm(x, "mae") for x in a], list(map(D, r[1:4])))
            if m != "zero":
                self.assertEqual(mm(a[0], "grid_mae"), D(r[4]))
                self.assertEqual(r[5], a[0]["left"]+" / "+a[0]["right"])
        for r in tables[1][12:]:
            match = dict(variant="base", world=r[1], ref=lookup[r[0]], layer="all")
            a = pick(effects, groups="0-7", **match)
            b = pick(effects, groups="1-7", **match)
            self.assertEqual([mm(a, "gain"), mm(a, "group_median"), mm(b, "gain")],
                             [D(r[j]) for j in (2, 3, 6)])
            self.assertEqual(r[4], a["group_win"])
            self.assertEqual(r[5], a["pair_win"]+" / "+a["n"])
        for r in tables[2][2:]:
            a = pick(read_table("worlds"), variant="base", groups="0-7", rotate="both",
                     method=lookup[r[0]])
            self.assertEqual([mm(a, k) for k in ("PM_mae", "PF_mae", "MF_mae", "mean_max3")],
                             list(map(D, r[1:])))
        for i, r in enumerate(tables[3][2:6]):
            a = pick(read_table("sse"), groups="0-7", variant="base", ref=lookup[r[0][-1]],
                     world="PMF" if i % 2 else "P")
            self.assertEqual([a[k] for k in ("sse_lower", "lower_and_worse", "clear_and_worse",
                                             "plus_grid_loss")], r[2:])
        for v, r in zip(src.VARIANTS, tables[4][2:], strict=True):
            expected = [mm(pick(methods, groups="0-3", variant=v, world=w, method="transport"),
                           "mae") for w in "PMF"]
            expected.extend(mm(pick(effects, groups="0-3", variant=v, world="P",
                                    ref=ref, layer="all"), "gain") for ref in score.REFS)
            self.assertEqual(expected, list(map(D, r[1:])))

    def test_replay(self):
        for name, raw in score.Audit().report().items():
            self.assertEqual(src.digest(raw), src.digest((src.HERE/name).read_bytes()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
