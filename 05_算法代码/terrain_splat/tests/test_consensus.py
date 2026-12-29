import unittest
import numpy as np
from terrain_splat.consensus import common_gradient, signed_vote, update, match_movement

class GradientTests(unittest.TestCase):
    def test_interval(self):
        x=np.array([-4.,-1.,0.,1.,-9.,.1])
        y=np.array([-3.,1.,7.,2.,-11.,-3.])
        np.testing.assert_array_equal(common_gradient(x,y),[-3.,0.,0.,1.,-9.,0.])
        np.testing.assert_array_equal(signed_vote(x,y),[-3.5,0.,0.,1.5,-10.,0.])
        np.testing.assert_array_equal(common_gradient(y,x),common_gradient(x,y))
    def test_descent_at_one_iterate(self):
        rng=np.random.default_rng(210)
        g,h=rng.normal(size=(2,2048))
        action=update(common_gradient(g,h))
        for v in (g,h):
            self.assertTrue(np.all(action*v<=0.))
        self.assertTrue(np.max(abs(action))<=.01)
    def test_nonfinite_not_hidden(self):
        self.assertTrue(np.isnan(common_gradient(np.array([np.nan]),np.array([1.]))[0]))
    def test_mismatch(self):
        with self.assertRaises(ValueError):
            common_gradient(np.zeros(4),np.zeros(3))
        with self.assertRaises(TypeError):
            common_gradient(np.ones(2,int),np.ones(2,int))
    def test_budget(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional tensor extension')
        for k in (1,10000):
            x=torch.linspace(-1,2,k)
            x[::4]=0.
            for ratio in (.0,.01,.5,.91,1.,1.3):
                n=.01*torch.count_nonzero(x).item()
                a=match_movement(x,n*ratio)
                self.assertLessEqual(abs(float(a.abs().double().sum())-n*min(1.,ratio)),1e-5)
                self.assertTrue(bool((x*a>=0.).all() and a.abs().max()<=.01000001))
                self.assertTrue(bool((a[x==0]==0.).all()))
        x=torch.tensor([1.e-24,.8,-.008,0.])
        np.testing.assert_allclose(match_movement(x,.026).numpy(),[.006,.01,-.01,0],atol=2e-8)

if __name__=='__main__':
    unittest.main()
