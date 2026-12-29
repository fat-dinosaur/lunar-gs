"""Compare grouped event sweep against an exhaustive threshold loop on ties."""
import unittest
import numpy as np
from score53 import sweep

class TestSweep(unittest.TestCase):
    def test_sweep(self):
        rng=np.random.default_rng(353)
        for i in range(151):
            n=1+i
            g=rng.integers(0,1+i%29,n)/2.
            m=rng.integers(0,2,(2,n))
            e=rng.integers(0,15,(2,n))*.125
            limit=int(rng.integers(0,n+1))
            r=sweep(g,*m,*e,limit)
            trial=[]
            for c in np.unique(np.r_[g,0.])[::-1]:
                u=g>c
                trial.append((np.where(u,e[1],e[0]).sum(),-c,
                              np.where(u,m[1],m[0]).sum(),u.sum()))
            ok=[a for a in trial if a[2]<=limit]
            self.assertEqual((len(trial),len(ok),min(k[2] for k in trial)),
                             (r['thresholds'],r['feasible'],r['min_gross']))
            if ok:
                self.assertEqual(min(ok),(r['fine'],-r['cut'],r['gross'],r['selected']))
            else:
                self.assertNotIn('cut',r)
if __name__=='__main__':
    unittest.main()
