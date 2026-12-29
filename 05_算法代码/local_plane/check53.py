"""Small exact comparisons before the E053 prediction lock."""
import unittest
import numpy as np
from switch53 import Supports,quadrant_count,routing,local,evidence,movement

class TestRules(unittest.TestCase):
    def test_quadrants(self):
        rng=np.random.default_rng(71)
        img=rng.random((13,19))<.17
        y,x=np.indices(img.shape).reshape(2,-1)
        iy,ix=np.nonzero(img)
        for rad in (0,1,4,12,36,972):
            inc=(abs(y[:,None]-iy)<=rad)&(abs(x[:,None]-ix)<=rad)
            want=sum((inc & (((y[:,None]-iy)*a)>0) & (((x[:,None]-ix)*b)>0))
                     .any(axis=1).astype(int) for a in (-1,1) for b in (-1,1))
            np.testing.assert_array_equal(quadrant_count(img,y,x,np.full_like(x,rad)),want)

    def test_symmetric_knn(self):
        z=np.arange(20*10).reshape(10,20)
        for pattern in (z%3!=0,z>=0):
            op=Supports(pattern,z)
            xy=np.argwhere(z>=0)
            dist,d=op.nearest(xy)
            q=np.argwhere(pattern)
            a=((q[None]-xy[:,None])**2).sum(-1)
            k=np.argsort(a,axis=1,kind='stable')[:,:16]
            np.testing.assert_array_equal(np.sqrt(np.take_along_axis(a,k,1)),dist)
            np.testing.assert_array_equal(z[pattern][k],d)
            out=op.counts(xy[:,0],xy[:,1],z.ravel(),z.ravel()+10,np.ones(len(xy),bool))
            for i,m in enumerate((.35,.7,.175)):
                for j in (0,1):
                    np.testing.assert_array_equal(out[2*i+j],np.sum(
                        abs(z.ravel()[:,None]+10*j-d)<=1.5+dist*m,1))

    def test_local_gate(self):
        def fit(step,travel=0,loss=.2,skip=0):
            return dict(d=np.array([10.+step]),travel=np.array([travel]),
                        after=np.array([loss]),skip=np.array([skip]))
        for t,ok in [(fit(.1),True),(fit(.1,.8),False),(fit(0.),False),
                     (fit(.2,skip=2),False),(fit(-.2),False),(fit(.1,loss=2.),False)]:
            self.assertEqual(bool(local(np.array([10.]),fit(.1),t)[1][0]),ok)

    def test_lock_switch_and_shadow(self):
        n=8
        zero=np.zeros(n)
        left=np.ones(n,dtype=bool)
        a=(zero+10,zero+.5,left,np.array([.8,.8,.4,.4,.4,.4,.4,.4]),
           np.array([.8,.8,.4,.4,.4,.4,.4,.4]))
        q=np.array([.9,.9,.7,.2,.2,.2,.2,.2])
        b=(zero+15,zero-.1,q>=.6,q,q)
        rev=np.full((n,40),np.nan)
        rev[0,20]=10.5
        rev[3,20]=19
        quad=np.array([3,3,3,4,4,2,1,0])
        v=evidence(a,b,rev,(np.arange(n),np.full(n,30)),quad,
                   np.tile([[1],[9],[4],[10],[0],[0]],(1,n)))
        sel,diag=routing(v)
        self.assertEqual(np.flatnonzero(diag['lock']).tolist(),[0])
        self.assertEqual(np.flatnonzero(sel['N']).tolist(),[1,2,3,4])
        self.assertEqual(np.flatnonzero(sel['Nvalid']).tolist(),[1,2,3])
        self.assertTrue(sel['C'][1:].all() and not sel['C'][0])
        np.testing.assert_allclose(movement(v,'N',sel['N']),[.5,-.1,-.1,0,0,.5,.5,.5])
        np.testing.assert_array_equal(sel['B6'],False)
        np.testing.assert_array_equal(sel['B3'],True)

if __name__=='__main__':
    unittest.main()
