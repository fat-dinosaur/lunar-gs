"""Artificial arrays only. Run from this folder with the project Python."""
import unittest
from types import SimpleNamespace
import numpy as np
import phase33 as x


class Phase(unittest.TestCase):
    def test_rotations(self):
        for n in x.SIDE:
            m=x.transforms(n)
            labels=np.arange(n*n).reshape(n,n)
            for k,indices in enumerate(m):
                rotated=np.rot90(labels,k%4)
                expected=np.fliplr(rotated) if k>=4 else rotated
                np.testing.assert_array_equal(indices,expected.ravel())
                # Independent coordinates, including the order of the two maps.
                z=np.arange(n)-(n-1)/2.
                e,b=np.meshgrid(z,z)
                pt=e.ravel()+1j*b.ravel()
                target=1j**(k%4)*(-np.conj(pt) if k>=4 else pt)
                np.testing.assert_array_equal(pt[indices],target)

    def test_identical(self):
        rng=np.random.default_rng(308)
        for n in x.SIDE:
            a=rng.normal(size=(9,n*n))
            with self.subTest(n=n):
                scores,rms=x.curves(a,a*.7+1.,n)
                self.assertTrue((rms>=x.CONTRAST).all())
                np.testing.assert_allclose(scores[0],1.,atol=2e-15)
                self.assertTrue((scores[1:]<.95).all())
                for j,index in enumerate(x.transforms(n)):
                    b=a[:,np.argsort(index)]
                    self.assertEqual(j,int(np.argmax(x.curves(a,b,n)[0][:,7])))

    def test_winner(self):
        v=np.array([.25,.25,1.,np.nan])
        self.assertEqual(x.winner(v,np.array([True,True,False,False])),(0,2))
        self.assertIsNone(x.winner(v,np.zeros(4,bool)))
        with self.assertRaises(ValueError):
            x.winner(v,np.ones(4,bool))

    def test_support(self):
        win=SimpleNamespace(line0=7,sample0=2,shape=(4,6))
        p=SimpleNamespace(line=np.array([8,8.5,8.5,10.]),sample=np.array([2.5,3.5,5.,7.]))
        ids=x.footprint(p,SimpleNamespace(window=win))
        np.testing.assert_array_equal(ids,[[6,7,-1,-1],[7,8,13,14],[9,-1,15,-1],[23,-1,-1,-1]])
        q=np.full((2,85,4),-1,dtype=np.int32)
        q[:,:,0]=1
        q[0,:49,0]=3
        q[0,49,1]=q[0,50,1]=7
        q[1,0,0]=7
        d=x.shared(q,8,0,{0})[0]
        self.assertEqual(d,dict(n=2,any_native=2,here_native=0,any_points=36,here_points=0))
        d=x.shared(q,8,1,{1})[1]
        self.assertEqual(d,dict(n=2,any_native=2,here_native=1,any_points=49,here_points=48))


if __name__=="__main__":
    unittest.main()
