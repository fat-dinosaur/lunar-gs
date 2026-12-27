"""R192. Small adversarial checks and full-data regression."""
import copy
from fractions import Fraction as F
from itertools import product
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a
import stress
import pairing
import bounds
import check


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = a.load()
        cls.rows,cls.reasons,cls.support = a.grid(cls.data)
        cls.cases = stress.cases(cls.rows)

    def test_missing_and_boundaries(self):
        from decimal import Decimal as D
        v = [D(".000009")]*3+[D("0"),D("-.000009")]
        self.assertEqual(a.evaluate(v,128,16)["raw"],[1,0,-1])
        self.assertTrue(a.evaluate(v,128,16)["valid"])
        self.assertFalse(a.evaluate(v,127,16)["valid"])
        self.assertFalse(a.evaluate(v,128,15)["valid"])
        self.assertFalse(a.evaluate([D(".000008999999")]*5,128,16)["valid"])
        self.assertFalse(a.evaluate(None,0,0)["valid"])
        with self.assertRaises(ValueError):
            a.evaluate([1,1,2,0,0],128,16)
        self.assertEqual(stress.completion({"a_identity":.4,"b_identity":None}),(-1.,.4))

    def test_mask_tamper(self):
        m = self.data[128,0]["groups"][1]["mask"]
        for key,value in (("n",m["n"]+1),("digest","0"*64),("quadrants",[0]*4),
                          ("bits",bytes([bytes.fromhex(m["bits"])[0]^1]).hex()+m["bits"][2:])):
            with self.assertRaises(ValueError):
                a.decode(dict(m,**{key:value}))

    def test_main(self):
        self.assertEqual(len(self.rows),360)
        for w in a.WIDTHS:
            x = [c for c in a.criteria(self.rows) if c["width_m"]==w and c["mask"]=="clean"]
            self.assertEqual([r["pair"] for r in x if r["met"]],["TF"] if w==128 else [])
            self.assertEqual([r["identity_n"] for r in x],[15 if w==128 else 9]*4)
        self.assertFalse(any(t["signed"] or t["survive"] for t in self.rows))
        self.assertAlmostEqual(self.cases[128,"guard",-3]["north"],.7227851738525709)
        self.assertEqual([k for k in a.K if not self.cases[64,"clean",k]["common"]],[-5,-3,-2,3,6,7])
        self.assertEqual(len(self.reasons),720)

    def test_signed_gate(self):
        p = self.data[128,0]
        g = copy.deepcopy(p["groups"][0])
        m = "G"
        old = dict(a_d=2,b_d=2,witness=1)
        for t in a.PH:
            g["moments"][m+t] = [1,1,a.D(".96"),0,0]
            g["extra"][m+t] = {"mask":g["mask"],
                               "moments":[[1,1,a.D(x),0,0] for x in (".96",".95",".94")]}
        self.assertEqual(a.row(p,g,m,old)[0]["signed"],1)
        for key,value in (("a_d",-2),("b_d",0),("witness",0)):
            self.assertEqual(a.row(p,g,m,dict(old,**{key:value}))[0]["signed"],0)
        g["extra"]["Gb"]["moments"][2][2] = a.D(".96")
        self.assertEqual(a.row(p,g,m,old)[0]["signed"],0)

    def test_adversarial_support(self):
        z = [[self.cases[128,b,k] for b in ("clean","guard")] for k in a.K]
        env = stress.envelope(self.cases,128,("clean","guard"))
        vals = []
        for bits in product((0,1),repeat=15):
            selected = [row[i] for row,i in zip(z,bits,strict=True)]
            d = sum(x["gain"] for x in selected)/15
            dn = sum(x["over_north"] for x in selected)/15
            vals.append((d,dn,sum(bits),sum(x["gain"]>0 for x in selected)))
        for func,side in ((min,"low"),(max,"high")):
            for j,key in ((0,"gain"),(1,"over_north"),(3,"wins")):
                self.assertAlmostEqual(env[side][key],func(t[j] for t in vals),14)
        self.assertEqual(min(t[2] for t in vals if t[1]<=0),4)

    def test_wrong_permutations(self):
        for p in pairing.pairs(self.data):
            self.assertLessEqual(p["shared"],p["eligible_pair_sites"])
            if (p["width_m"],p["k"],p["outer"],p["inner"],p["axis"])==(128,-3,"clean","guard","north"):
                self.assertEqual((p["shared"],p["new"]),(0,223))
        for s in (set(),{0,2,4},{24,28,64,128}):
            for axis in ("east","north"):
                edges = pairing.permute(s,axis)
                self.assertEqual({x for x,y in edges},s)
                self.assertEqual({y for x,y in edges},s)

    def test_bounds_endpoints(self):
        x = bounds.compute(self.data)
        for item in x["moments.csv"]:
            w,k = item["width_m"],item["k"]
            for b in ("inner","outer"):
                g = next(z for z in self.data[w,k]["groups"] if z["tag"]==item[b])
                for u in ("Ta","Tb","Fa","Fb"):
                    a1,a2,c = map(float,g["moments"][u][:3])
                    r = c/math.sqrt(a1*a2)
                    self.assertLessEqual(item[u+"_lo"],r)
                    self.assertLessEqual(r,item[u+"_hi"])

    def test_bounds_synthetic(self):
        for aa,bb,c in ((1,1,0),(1,3,-1),(6,4,2),(2,2,2),(0,0,0)):
            L = (F(2),F(4),F(3,2))
            U = (L[0]+aa,L[1]+bb,L[2]+c)
            lo,hi = bounds.corr_certificates(L,U)
            for p,q,r in product(range(7),range(5),range(-4,5)):
                mid = (p,q,r)
                rem = (aa-p,bb-q,c-r)
                if min(rem[:2])<0 or bounds.det(mid)<0 or bounds.det(rem)<0:
                    continue
                corr = (L[2]+r)/math.sqrt((L[0]+p)*(L[1]+q))
                self.assertTrue(lo/bounds.SCALE<=corr<=hi/bounds.SCALE)

    def test_compare(self):
        verified = check.check()
        self.assertEqual(verified["csv"]["leaves"],13680)
        self.assertEqual(verified["summary"]["leaves"],806)


if __name__=="__main__":
    unittest.main(verbosity=2)
