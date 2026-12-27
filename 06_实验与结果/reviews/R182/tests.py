"""Regression tests and independent, small exhaustive checks for R182."""
from itertools import combinations, product
import csv
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import review as r
import near
import stress


def rows(name):
    with (r.ROOT/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def test_basis(self):
        self.assertEqual(len(r.ANCHORS),85)
        self.assertEqual(len(set(r.Q)),225)
        for i,(a,b,d,f) in enumerate(r.PARAMS):
            def height(x,y):
                radius = (x*x+y*y)/4096
                basis = math.exp(-2*radius) if f=="G" else max(1-radius,0)**2
                return round((a*x+b*y)/8 + 8*d*basis)

            self.assertEqual(r.Q[i],tuple(height(*xy) for xy in r.ANCHORS))
            self.assertEqual(stress.swapped(stress.swapped(i)),i)

    def test_no_filter_and_exact_ties(self):
        def sample(score,other,n=1):
            return {"peak":[[[-2.,n,score,other]]]}

        i,v,n = r.top([sample(.9,None,2),sample(.9,.98),sample(.88,.99)],[0,1,2],0,0)
        self.assertEqual((i,v[3],n),(0,None,3))
        opts = list(near.options([[0,1,.9,None],[0,1,.899,.99],[0,1,.898999,.99]],range(3)))
        self.assertEqual(opts[1],("0.001",[0,1]))

    def test_comparison(self):
        # Independently index by residue class and minimize negative training scores.
        groups = {"F":{0},"T":set(range(0,225,9)),
                  "G":{i for i in range(225) if i%9 in (0,1,3,5,7)},
                  "P":{i for i in range(225) if i%9 in (0,2,4,6,8)}}
        wins = rows("wins.csv")
        self.assertEqual(len(wins),960)
        for row in wins:
            p = self.data[int(row["width"]),int(row["k"])]
            m = r.MAPS.index(row["code"])
            ids = groups[row["family"]]
            vals = []
            for tag,label in enumerate(r.TAGS):
                z = {i:q["peak"][m][tag] for i,q in enumerate(p["profiles"]) if i in ids}
                win = min(z,key=lambda i:(-z[i][2],i,z[i][0]))
                self.assertEqual(win,int(row[label+"_i"]))
                self.assertEqual(z[win][0],float(row[label+"_h"]))
                if tag:
                    vals.append(-1. if z[win][3] is None else z[win][3])
            self.assertEqual(float(row["value"]),min(vals))
        self.assertEqual(sum(int(row["witness"]) for row in wins if row["width"]=="128"),0)
        self.assertEqual(sum(int(row["witness"]) for row in wins if row["width"]=="64"),5)

    def test_distance_boundary(self):
        a,b = near.conflicts([(0,0),(32,-32)])
        self.assertEqual(a,[[0,0],[0,0]])
        self.assertEqual(b,[(32,0,1),(64,0,1)])
        a,_ = near.conflicts([(0,0),(33,-32)])
        self.assertEqual(a,[[2,1],[2,1]])
        a,_ = near.conflicts([(0,0),(33,33)])
        self.assertEqual(a,[[2,1],[0,0]])

    def test_all_small_graphs(self):
        for n in range(1,6):
            edges = list(combinations(range(n),2))
            for mask in range(1<<len(edges)):
                adjacency = [0]*n
                edge_set = {e for bit,e in enumerate(edges) if mask & (1<<bit)}
                for u,v in edge_set:
                    adjacency[u] |= 1<<v
                    adjacency[v] |= 1<<u
                true_size = max(k for k in range(1,n+1) if any(
                    set(combinations(vertices,2))<=edge_set for vertices in combinations(range(n),k)))
                self.assertEqual(len(near.clique(adjacency)),true_size)

    def test_witness_edges(self):
        keys = ("width","k","code","train","family","gap")

        def key(row):
            return tuple(row[k] for k in keys)

        cases = {key(x):x for x in rows("near.csv")}
        self.assertEqual(len(cases),12000)
        examples = rows("examples.csv")
        self.assertEqual(len(set(map(key,examples))),1500)
        for e in examples:
            w,k,m,train,f,gap = key(e)
            p = self.data[int(w),int(k)]
            peaks = [z["peak"][0][8-int(train)] for z in p["profiles"]]
            winner = max(peaks[i][2] for i in near.POOLS[f])
            possible = {i for i in near.POOLS[f] if peaks[i][2]>=winner-float(gap)}
            case = cases[key(e)]
            self.assertEqual(len(possible),int(case["n"]))
            for pre,metric in (("","sup_m"),("free_","shift_free_m")):
                ids = set(map(int,e[pre+"ids"].split()))
                self.assertTrue(ids <= possible)
                self.assertEqual(len(ids),int(case[pre+"clique"]))
                for i,j in combinations(ids,2):
                    self.assertGreater(r.distance(i,peaks[i][0],j,peaks[j][0])[metric],4)

    def test_incompatible(self):
        q = self.data[128,2]["profiles"]
        self.assertEqual(max(t["peak"][0][2][2] for t in q),q[18]["peak"][0][2][2])
        for i,h in ((179,515.5),(6,518.)):
            peak = q[i]["peak"][0][2]
            self.assertEqual(h,peak[0])
            self.assertLess(q[18]["peak"][0][2][2]-peak[2],.010)
        self.assertEqual(r.distance(179,515.5,6,518.)["shift_free_m"],8.25)
        self.assertEqual(r.distance(178,515.5,5,518.)["shift_free_m"],8.125)

    def test_decisions(self):
        for p in self.data.values():
            r.validate(p)
        w = [r.readout(p,m,f) for p in self.data.values() for m,f in product(range(8),r.FAMILIES)]
        records,_,tests = r.pair_table(w)
        self.assertFalse(any(item["met"] for item in tests.values()))
        self.assertAlmostEqual(tests["128_TF"]["full"],.055039878085312764,14)
        self.assertEqual([tests["64_"+s]["common_n"] for s in r.PAIRS],[13,12,13,13])
        self.assertEqual([x["k"] for x in records if x["width"]==128 and x["code"]=="R180M"
                          and x["pair"]=="TF" and not x["common"]],[5])


if __name__=="__main__":
    unittest.main(verbosity=2)
