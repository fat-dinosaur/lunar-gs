import unittest
import numpy as np
from terrain_splat.protection import safe_depth,clip_suggestion

class TestProtection(unittest.TestCase):
    def test_endpoints(self):
        r=safe_depth(10,np.array([7,9,11]),np.array([8,12,12]))
        np.testing.assert_array_equal(r.lo,[6,10,10])
        np.testing.assert_array_equal(r.hi,[10,10,12])
        np.testing.assert_array_equal(clip_suggestion(10,[7,9,11],[8,12,12],[5,9,11]),
                                      [6,10,11])
        self.assertFalse(safe_depth(10,7,8,max_error=.25).feasible)

    def test_direct(self):
        for t in (0,.1,.75,2.):
            for cap in (.5,1.5,np.inf):
                z=np.linspace(7,11,9)
                out=safe_depth(9,z[:,None],z[:,None]+1,t,cap)
                x=np.linspace(4,16,241)[None,:]
                keep=np.ones((len(z),x.shape[1]),bool)
                for p in (z[:,None],z[:,None]+1):
                    keep&=((x-p)**2<=(9-p)**2+t*t+1e-12)&(abs(x-p)<=cap+1e-12)
                np.testing.assert_array_equal((x>=out.lo-1e-12)&(x<=out.hi+1e-12),keep)
    def test_limits(self):
        self.assertEqual(clip_suggestion(10.,9.,11.,30.),10.)
        for args in ((0,1,2),(1,2,1),(1,1,np.nan),(1,1,2,-1),(1,1,2,0,-2)):
            with self.assertRaises(ValueError):
                safe_depth(*args)
        with self.assertRaises(ValueError):
            clip_suggestion(10,7,8,np.nan)
