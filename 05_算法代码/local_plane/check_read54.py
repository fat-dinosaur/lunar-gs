"""Compare compressed geometry and its exact 3-D evaluation on irregular masks."""
import unittest,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from check54 import test_case
from surface54 import Fitter
from read54 import reads,actual_geometry,atlas,MODES
from trial54 import fit_parts

class Audit(unittest.TestCase):
    def test_queries(self):
        photo,d,ok=test_case()
        active=np.isfinite(d)
        active[1::3,::4]=False
        m=Fitter(os.environ['SURFACE_LIB'])
        with ThreadPoolExecutor(max_workers=3) as pool:
            f=fit_parts(m,photo,d,ok,active,3,pool)
        np.testing.assert_array_equal(f,m.fit(photo,d,ok,active))
        q=active.copy()
        q[1::2,1::2]=False
        pred=reads(d,f,active,q)
        self.assertEqual(set(pred),set(MODES))
        cam=dict(fx=75.,fy=79.,cx=20.,cy=81.,baseline=.21)
        g=actual_geometry(d,f[:,1],active,70,cam)
        index=atlas(active)
        for i,(u,v) in enumerate(zip(*np.nonzero(q))):
            ray=np.array([(v-20)/75.,(u+70-81)/79.,1.])
            den=num=0.
            for y in range(max(u-1,0),min(u+2,d.shape[0])):
                for x in range(max(v-1,0),min(v+2,d.shape[1])):
                    k=index[y,x]
                    if k<0:
                        continue
                    n=g['normal'][k]
                    cen=g['mean'][k]
                    hit=ray*((n@cen)/(n@ray))
                    off=hit-cen
                    C=np.zeros((3,3))
                    C[np.triu_indices(3)]=g['cov'][k]
                    C+=np.triu(C,1).T
                    eig,Q=np.linalg.eigh(C)
                    if eig[1]<=0 or abs(eig[0])>1.e-11*eig[2]:
                        raise ArithmeticError('unexpected rank')
                    inv=(Q[:,1:]/eig[1:])@Q[:,1:].T
                    V=np.zeros((3,3))
                    V[np.triu_indices(3)]=f[k,1,8:14]
                    V+=np.triu(V,1).T
                    a=np.array([1.,(v-x)/3.,(u-y)/3.])
                    self.assertGreaterEqual(np.linalg.eigvalsh(V)[0],-1.e-9)
                    weight=np.exp(-.5*off@inv@off)/(.01+a@V@a)
                    den+=weight
                    num+=weight*cam['baseline']*cam['fx']/hit[2]
            self.assertAlmostEqual(pred['AS'][i],num/den,9)

if __name__=='__main__':
    unittest.main()
