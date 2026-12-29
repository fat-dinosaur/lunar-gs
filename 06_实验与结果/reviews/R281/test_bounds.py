"""Small exact checks. No POLAR data, no network, no writes."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source import np
from linked import UNIT, ranges
from counts import hits, supply


class Check(unittest.TestCase):
    def compare(self, req, opt):
        base = np.array(req, dtype=np.int64)
        extra = np.array(opt, dtype=np.int64).reshape(-1,4)
        bounds = ranges(base,extra)
        rows = []
        for bits in product((0,1), repeat=len(opt)):
            rows.append(tuple(map(int,base+extra[np.array(bits,bool)].sum(axis=0))))
        valid = [Fraction(a+b,c+d) for a,b,c,d in rows if c+d]
        for name,f in (("min",min),("max",max)):
            self.assertEqual(bounds["sum_"+name], f(a+b for a,b,c,d in rows))
            self.assertEqual(bounds["pool_"+name], f(valid,default=None))
            self.assertIn(bounds["pool_n_"+name],[c+d for a,b,c,d in rows if
                          (not c+d and not valid) or (c+d and Fraction(a+b,c+d)==f(valid))])
        if min(req[2:])==0:
            self.assertIsNone(bounds["eq_outer_min"])
            self.assertIsNone(bounds["eq_witness_max"])
            return
        means = {(Fraction(a,c)+Fraction(b,d))/2 for a,b,c,d in rows}
        for name in ("min","max"):
            self.assertIn(bounds["eq_witness_"+name],means)
        self.assertLessEqual(bounds["eq_separate_min"],bounds["eq_outer_min"])
        self.assertLessEqual(bounds["eq_outer_min"],min(means))
        self.assertGreaterEqual(bounds["eq_separate_max"],bounds["eq_outer_max"])
        self.assertGreaterEqual(bounds["eq_outer_max"],max(means))

    def test_edge_cases(self):
        self.compare([0,0,0,0],[])
        self.compare([1,-2,3,4],[])
        self.compare([0,1,0,3],[[1,-1,1,1],[0,0,0,0],[0,-1,0,1]])
        self.compare([0,0,0,0],[[2,2,1,1],[2,0,1,0],[0,-3,0,1]])
        self.compare([0,0,1,1],[[1,-1,1,1]])
        self.compare([99*UNIT*300000,-98*UNIT*500000,300000,500000],
                     [[-99*UNIT,99*UNIT,1,1],[99*UNIT,0,1,0],[7,6,1,1]])

    def test_exact(self):
        rng = random.Random(281)
        for _ in range(120):
            m,n = rng.randint(1,9),rng.randint(1,9)
            req = [rng.randint(-100,100),rng.randint(-100,100),m,n]
            extra = []
            for j in range(rng.randrange(1,8)):
                i,k = rng.choice([(0,0),(1,0),(1,1),(0,1)])
                extra.append([rng.randint(-20,20)*i,rng.randint(-20,20)*k,i,k])
            self.compare(req,extra)

    def test_inclusive_and_empty(self):
        # 1 px just qualifies, an absent candidate never does, 1 m counts.
        d = dict(cand=np.array([[101,0],[0,0],[120,130],[70,100.]]),
                 dref=np.full(4,100.), truth=np.full(4,6.),
                 d42=np.full(4,120.), dp=np.full(4,100.),
                 raw=np.full(4,5.), photo=np.full(4,6.))
        row = supply(hits(d,600),np.ones(4,bool))
        self.assertEqual((row["found"],row["complete"],row["T_px"],row["T_m"]),(3,2,2,3))
        self.assertEqual((row["old_px"],row["old_m"],row["raw_m"],row["net_m"]),(4,4,4,-1))


if __name__=="__main__":
    unittest.main()
