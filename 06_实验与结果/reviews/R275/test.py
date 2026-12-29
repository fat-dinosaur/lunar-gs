"""Exact small cases and numerical audit invariants, no external files beyond the pinned tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from statistics import median
import unittest
from tables import Bench, PAIRS, successes, index
from reference import exact_limits, envelope, bounds
from support import switch_bounds, supply, read_bounds, missing56
from spatial import unseen, blocks
from effects import contrast, average, root
from tipping import breaks
from kernel import audit_one
from addresses import corners, ratio_range, caps, joint


class Theory(unittest.TestCase):
    def test_common_error(self):
        for r,t,h in product(range(-5,6),range(-5,6),range(6)):
            g = abs(r)-abs(t)
            v = [abs(r-x)-abs(t-x) for x in range(-h,h+1)]
            self.assertEqual(exact_limits(r,t,h),(min(v),max(v)))
            self.assertLessEqual(max(abs(k-g) for k in v),2*min(h,abs(t-r)))

    def test_envelope(self):
        for v in combinations_with_replacement((-1000,-100,-21,-20,0,14,20,70,101,999),3):
            score = lambda t:sum(abs(k-t) for k in v)/F(len(v))
            d = median(v)
            x = dict(mode="toy",layer="fine",gross=0,n=len(v),mae=score(0)/1000,bias=sum(v)/F(1000*len(v)),
                     fine_offset=F(d,1000),debiased=score(d)/1000,
                     lt20=sum(abs(k)<=20 for k in v),lt100=sum(abs(k)<=100 for k in v))
            for c in (0,12,20,70,95,100):
                lo,hi = envelope(x,F(c))
                self.assertTrue(lo<=score(c)<=hi)

    def test_support(self):
        self.assertEqual(successes({"n":"0","gross":"","lt20":"","d_gt1":""}),(0,0,0))
        self.assertIsNone(average([5,6],[0,0]))
        self.assertIsNone(root(1,1))
        self.assertAlmostEqual(root(1,-2),2/3)
        with self.assertRaises(ValueError):
            index([dict(a=1),dict(a=1)],("a",))
        for m in range(5):
            vals = {sum(r) for r in product((-1,0,1),repeat=m)}
            self.assertEqual(vals,set(range(-m,m+1)))
        # Aggregates for old/new candidate hits and their union determine the contingency.
        for rows in product(((0,0),(1,0),(0,1),(1,1)),repeat=4):
            a,t = map(sum,zip(*rows))
            union = sum(map(max,rows))
            self.assertEqual((union-a,union-t,a+t-union,len(rows)-union),
                             tuple(rows.count(r) for r in ((0,1),(1,0),(1,1),(0,0))))

    def test_scalar(self):
        self.assertEqual(audit_one([],None,[],None,1)["delivered"],(0,0))
        self.assertEqual(audit_one([2],2,[2],2,1)["delivered"],(0,0))
        self.assertEqual(audit_one([2],2,[4],4,1)["delivered"],(-1,1))
        self.assertEqual(audit_one([2],2,[4],4,1,(3,3))["delivered"],(0,0))
        self.assertEqual(audit_one([],None,[4],4,1)["delivered"],(0,1))
        self.assertEqual(audit_one([1],1,[2],2,0,(1,1))["damage"],(1,1))
        with self.assertRaises(ValueError):
            audit_one([1],2,[1],1,1)
        with self.assertRaises(ValueError):
            audit_one([],None,[],None,1,(2,1))
        # Endpoints and gaps, including isolated simultaneous ties.
        for r,t,h in product(range(-2,3),range(-2,3),range(3)):
            args = ([1,r],r,[0,t],t,h)
            full = audit_one(*args,(-2,2))
            singles = [audit_one(*args,(F(i,2),F(i,2))) for i in range(-4,5)]
            for one in singles:
                self.assertEqual(one["pool"][0]+one["choice_gain"][0],one["delivered"][0])
            for key in full:
                v = [s[key][0] for s in singles]
                self.assertEqual(full[key],(min(v),max(v)))

    def test_lamp_overlap(self):
        # Enumerate ternary hits on three addresses, with blank distinct from tie.
        options = {}
        for v in product((None,-1,0,1),repeat=3):
            n = 3-v.count(None)
            if n:
                options.setdefault((n,v.count(1),v.count(-1)),[]).append(v)
        for u,v in product(options,repeat=2):
            vals = []
            for x,y in product(options[u],options[v]):
                obs = [[t for t in pair if t is not None] for pair in zip(x,y)]
                means = [F(sum(g),len(g)) for g in obs if g]
                vals.append(sum(means)/len(means))
            self.assertEqual(ratio_range([list(corners(u,v,3))]),(min(vals),max(vals)))
        self.assertEqual(caps(5,3,4,2),(5,1,0))

    def test_threshold_uncertainty(self):
        # With error <= 1/2 the true hit at 1 is contained in the old 2-bin.
        vals = [F(x,2) for x in range(-5,6)]
        for a,t,x in product(vals,vals,(F(-1,2),0,F(1,2))):
            delta = int(abs(t-x)<=1)-int(abs(a-x)<=1)
            self.assertTrue(int(abs(t)<=F(1,2))-int(abs(a)<=2)<=delta<=
                            int(abs(t)<=2)-int(abs(a)<=F(1,2)))


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = Bench()

    def test_switch(self):
        z = index(switch_bounds(self.b),("exp","base","new","group"))
        v = index(breaks(self.b),("exp","base","new","group","weight"))
        for key,r in z.items():
            if r["group"] in PAIRS:
                continue
            t = v[key+("record",)]
            self.assertEqual(t["seen_net"],r["le1m_net"])
            self.assertEqual(t["unseen"],r["active_unscored"])
            if t["unseen"]:
                self.assertAlmostEqual(abs(t["observed_contribution_mm"])*t["Y"],
                                       t["tie_gap_mm"]*t["unseen"],delta=1e-5)
        q = z[53,"G","B96","pooled"]
        self.assertEqual((q["le1m_lo"],q["le1m_hi"]),(19380,51566))
        self.assertLess(z[53,"G","B96","drop_A"]["le1m_lo"],0)
        for p in PAIRS:
            x = self.b.row(55,p,"G","flip")
            self.assertEqual(int(x["gross"]),int(x["orig_gross"]))
            self.assertEqual(int(x["new_gross"]),0)
            y = self.b.row(53,p,"B96","fine")
            self.assertEqual(int(y["gross"]),127 if p=="B_30" else 0)
            self.assertEqual(int(y["selected"]),int(y["gross"]))
        self.assertEqual(z[55,"G","N","pooled"]["le1m_net"],-199)

    def test_read_supply(self):
        v = index(read_bounds(self.b),("init","group","base","new"))
        self.assertEqual(v["sgbm","pooled","zero","G"]["le20mm_lo"],-87933)
        combined = index(joint(self.b),("scope","base"))
        self.assertGreater(combined["ABC","X"]["address_lo_pp"],4.57)
        self.assertLess(combined["ABC","old"]["address_lo_pp"],0)
        s = supply(self.b)
        q = index(s,("pair","layer"))
        self.assertEqual(q["pooled","gross"]["T_minus_old_lo_halfpx"],1127)
        self.assertEqual(q["drop_B","gross"]["meter_T_only"],0)
        self.assertEqual(q["pooled","inside"]["T_one"],0)
        y = index(missing56(self.b,s),("group","metric"))
        self.assertEqual(y["pooled","one"]["hi"],1421667)

    def test_effect(self):
        b = self.b
        d = contrast(b,55,"raw","N","fine")
        self.assertLess(d["macro"],0)
        self.assertGreater(d["pooled"],0)
        self.assertAlmostEqual(d["B_tie"],0.166231074)
        z = index(bounds(b),("new","group","A_mm","B_mm","C_mm"))
        self.assertLess(z["AL","B",0,12,0]["hi"],-.359)
        self.assertLess(z["IP","six",0,16,2.5]["hi"],-.033)
        self.assertLess(z["AL","six",70,70,70]["hi"],-.691)
        self.assertGreater(z["AL","six",0,16,2.5]["hi"],0)

    def test_cluster(self):
        u = unseen(self.b)[0]
        self.assertGreater(u["unseen_high_ratio_lo"],.9767)
        self.assertGreater(u["structure_if_own_le1m_lo_m"],2.432)
        details,r = blocks(self.b)
        self.assertLess(r[0]["pooled_m"],0)
        self.assertGreater(r[0]["macro_m"],0)
        self.assertGreater(r[2]["pooled_m"],0)
        self.assertAlmostEqual(r[4]["removed_tie"],.055803961)
        self.assertEqual(sum(q["outer_scored_hits"] is None for q in details),4)


if __name__=="__main__":
    unittest.main(verbosity=2)
