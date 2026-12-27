"""E030 controls on artificial ledgers only. No kernels or estimation."""
from fractions import Fraction as F
from itertools import product
from math import nextafter
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shape_gate import gate as g


def toy(nc=3,nt=2):
    p,t=[],[]
    for i in range(nc+nt):
        worlds=g.WORLD[:2] if i<nc else g.WORLD
        for j,(law,b,w) in enumerate(product(g.LAW,(0,1),worlds)):
            d=g.LEVEL.get(w,1.)
            image=g.digest(str((i,law,w,b if d else 0)).encode())
            depth=d if d else (i%50+1)/100
            q=d if d else (.1*(i+1) if i<nc else .2)
            p.append(dict(group=i,slot=j,image=image,geom=-depth,geom_error="",endpoint=d,endpoint_error="",
                          profile=0.,profile_error="",cone=-depth,cone_score=q,cone_raw=-depth,
                          cone_edge=0,cone_error="",native=depth,native_score=q,
                          status="stationary",converged=0,winner=1,native_error="",
                          flat0="roundoff",flat="stationary",pos="stationary",neg="limit",
                          at_gain=0,at_depth=0,negative_fraction=0.,evals=10))
            t.append(dict(group=i,slot=j,law=law,turn=b,world=w,truth=d,image=image))
    return g.csv_rows(g.csv_bytes(p)),g.csv_rows(g.csv_bytes(t))


class TestScoring(unittest.TestCase):
    def test_edges(self):
        for d in (.05,.1,.2,.5):
            a,b=float(F(str(d))/2),float(F(str(d))*3/2)
            self.assertTrue(g.hit(a,d) and g.hit(b,d))
            self.assertFalse(g.hit(nextafter(a,0),d) or g.hit(nextafter(b,1),d))
        self.assertFalse(g.hit(0,0))
        self.assertEqual((g.sign_p(0,0),g.sign_p(5,1)),(1.,7/64))
        self.assertGreater(g.sign_p(75,53),.025)
        self.assertLess(g.sign_p(76,52),.025)

    def test_aggregate(self):
        p,t=toy()
        cut,peaks=g.calibrate(p,3,2)
        self.assertEqual(cut["native_score"],.2)
        self.assertEqual(cut["agree"],0.)
        records,stats,details,m=g.score(list(reversed(p)),t,cut,3,2)
        self.assertEqual(m,peaks)
        self.assertEqual(records[0]["native_score_hits"],0)  # .20 tie
        self.assertEqual(records[0]["native_abs_hits"],16)
        self.assertEqual(stats["methods"]["native_score"]["flat_groups"],0)
        self.assertEqual(stats["methods"]["native_abs"]["flat_groups"],2)
        self.assertEqual(stats["methods"]["agree"]["primary_success"],0)
        self.assertFalse(stats["formal_size"] or stats["passed"])
        self.assertEqual(len(details),14*7*5*3)
        self.assertEqual(stats["convergence"]["all"],0)
        self.assertEqual(stats["convergence"]["winner"],160)
        p[-1]["native_score"]="1e100"
        self.assertEqual(g.calibrate(p,3,2)[0],cut)

    def test_faults(self):
        for field,v in [("native","nan"),("native_score","inf"),("winner","2"),
                        ("native_error","ArithmeticError"),("slot","1")]:
            p,t=toy()
            p[0][field]=v
            with self.assertRaises(ValueError):
                g.calibrate(p,3,2)
        p,t=toy()
        cut,_=g.calibrate(p,3,2)
        def fail(a,b,c):
            with self.assertRaises(ValueError):
                g.score(a,b,c,3,2)
        fail(p[:-1],t,cut)
        fail(p,t[1:]+[t[1]],cut)
        fail(p,t,dict(cut,agree=.01))
        t[0]["world"]="M"
        fail(p,t,cut)
        t[0]["world"]="F"
        p[0]["image"]=t[0]["image"]="1"*64
        fail(p,t,cut)

    def test_failed_estimate(self):
        p,t=toy()
        idx=next(i for i,r in enumerate(t) if r["world"]=="D10")
        p[idx].update(native="0.0",native_score="0.0",native_error="LinAlgError",
                      status="error",converged="0",winner="0",flat="error",flat0="error",
                      pos="error",neg="error",evals="0")
        _,stats,_,_=g.score(p,t,g.calibrate(p,3,2)[0],3,2)
        self.assertEqual(stats["errors"]["native_error"],1)
        self.assertFalse(stats["criteria"]["no_exception"])
        self.assertEqual(stats["methods"]["native_abs"]["primary_success"],31)

    def test_mean_bound(self):
        # Compare independent rational product and mixtures, including ties.
        d=[16,7,-16,0,1]*10
        for m in [-999999,-200000,0,100000,760000,1000000]:
            e=F(0)
            for a in [F(1,8),F(1,4),F(1,2),F(3,4),F(1)]:
                part=F(1,5)
                for x in d:
                    part*=1+a*(F(x,16)-F(m,10**6))/(1+F(m,10**6))
                e+=part
            self.assertEqual(e,g.evalue(d,m))
        for d in ([-16]*128,[0]*128,[16]*128,[7,-3]*64):
            r=g.mean_bound(d)
            low=r["lower_millionths"]
            if low>-10**6:
                self.assertGreaterEqual(g.evalue(d,low),40)
            self.assertLess(g.evalue(d,low+1),40)
            self.assertEqual(r["positive"],g.evalue(d,0)>=40)
            self.assertEqual(r["above_tenth"],g.evalue(d,100000)>=40)

    def test_full_toy_size(self):
        p,t=toy(g.CAL,g.TEST)
        for r in p:
            if int(r["group"])<g.CAL:
                r.update(native_score="0")
            else:
                r.update(native_score="0" if float(r["endpoint"])==0. else "1")
        _,stats,_,_=g.score(p,t,g.calibrate(p)[0])
        self.assertTrue(stats["passed_and_above_tenth_mean"] and stats["met_75_and_passed"])
        self.assertEqual(stats["methods"]["native_score"]["wins"],128)
        self.assertEqual(stats["main_p_one_sided"],2.**(-128))


if __name__=="__main__":
    unittest.main()
