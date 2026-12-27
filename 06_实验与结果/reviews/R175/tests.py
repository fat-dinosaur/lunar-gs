"""Independent checks from the E034 input arrays and constructed boundary cases."""
import csv
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit as a


def alternative(d, w, k, code, method):
    if method == "zero":
        return 0
    result = []
    for t in sorted(a.OFF, key=lambda t: (abs(t), t)):
        scores = []
        for j in a.K:
            if method == "loo" and k-1 <= j <= k+1:
                continue
            if method == "buffer2" and k-2 <= j <= k+2:
                continue
            if method == "half" and j*k >= 0:
                continue
            if method in ("free", "oracle") and j != k:
                continue
            p = d[w,j]["rows"][t]["peak"][code]
            if method == "oracle":
                scores.append(min(-1 if not r or r[3] is None else r[3] for r in p[1:]))
            else:
                scores.append(p[0][2] if p[0] else -1.)
        v = sorted(scores)
        result.append((t,(v[(len(v)-1)//2]+v[len(v)//2])/2))
    return max(result, key=lambda r:r[1])[0]


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,_ = a.load()
        cls.rows = list(csv.DictReader((a.HERE/"selection.csv").read_text().splitlines()))

    def test_all_selections(self):
        self.assertEqual(len(self.rows),1664)
        seen = set()
        for row in self.rows:
            w,k,m,method = int(row["width"]),int(row["k"]),a.MAPS.index(row["code"]),row["scheme"]
            key = w,k,m,method
            self.assertNotIn(key,seen)
            seen.add(key)
            t = alternative(self.d,*key)
            self.assertEqual(t,int(row["tau"]))
            tests = [p[3] for p in self.d[w,k]["rows"][t]["peak"][m][1:]]
            self.assertEqual(row["value"],"" if None in tests else str(min(tests)))

    def test_ties(self):
        self.assertEqual(a.pick({-4:.5,3:.5,-3:.5,4:.5}),(-3,.5,4,0.))
        self.assertEqual(a.pick({-1:.5,0:.5,1:.5})[0],0)
        self.assertEqual(a.pick({-48:.7,47:.6})[0],-48)

    def test_threshold_gaps_and_missing(self):
        p = [[1,1,.96],[0,1,.96,.96],[4,1,.96,.96]]
        self.assertEqual(a.decision(p)["both"],1)
        p[2][0] += .5
        self.assertEqual(a.decision(p)["both"],0)
        p[2][0] = 0
        p[2][3] = None
        self.assertIsNone(a.transfer(p))
        self.assertEqual(a.decision(p)["both"],0)
        self.assertEqual(a.floor_score(None),-1)
        self.assertEqual(a.floor_score(0.),0)
        self.assertEqual(a.gain([(None,.5),(.5,None),(None,None)])["tie"],1)
        self.assertIsNone(a.gain([])["delta"])

    def test_zero_alone_can_mislead(self):
        self.assertEqual(a.interval_gap((10,14),(17,23)),2)
        self.assertEqual(a.interval_gap((10,17),(17,23)),-1)
        self.assertEqual(a.interval_gap((10,16),(17,23)),0)
        # Every pair of offsets is covered by the worst full-range envelope.
        for entry in a.envelopes(self.d):
            w,i,j = entry["width"],entry["i"],entry["j"]
            lo = max(r["lines"][1] for r in self.d[w,i]["rows"].values())
            hi = min(r["lines"][0] for r in self.d[w,j]["rows"].values())
            self.assertEqual(hi-lo-1,entry["A2_full"])
            self.assertGreater(hi,lo)

    def test_exclusion(self):
        for k in a.K:
            self.assertTrue(all(abs(j-k) >= 2 for j in a.train("loo",k)))
            self.assertTrue(all(abs(j-k) >= 3 for j in a.train("buffer2",k)))
            if k:
                self.assertEqual(set(a.train("half",k)),{j for j in a.K if j*k < 0})

    def test_support_coverage_and_zero(self):
        z = a.support(self.d)
        self.assertEqual(len(z),8352)
        for (w,k,t,m,side,track),v in z.items():
            self.assertEqual(v["n"],4*(13-side)**2)
            self.assertEqual(sum(v.values()),v["n"])
        for r in self.rows:
            if r["scheme"] in ("loo","zero"):
                self.assertEqual(r["support_any"],"0")
        self.assertTrue(any(r["support_any"]=="" for r in self.rows if r["scheme"]=="half"))

    def test_sweep_bounds(self):
        for w,k,m in product(a.WIDTHS,a.K,range(8)):
            rows = [r for r in self.rows if int(r["k"])==k and int(r["width"])==w
                    and r["code"]==a.MAPS[m]]
            free = next(r for r in rows if r["scheme"]=="free")
            oracle = next(r for r in rows if r["scheme"]=="oracle")
            self.assertEqual(float(free["joint"]),max(float(x["joint"]) for x in rows))
            self.assertEqual(float(oracle["delta"]),max(float(x["delta"]) for x in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
