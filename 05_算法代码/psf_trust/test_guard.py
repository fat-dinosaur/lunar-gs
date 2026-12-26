"""Certificate invariants and synthetic stress checks. No scene or truth imports."""
from fractions import Fraction as Q
from itertools import product
from math import isfinite
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psf_trust import safe_step,budget
from psf_trust.guard import certify,decide,Envelope
from psf_trust.prior import check_domain


class TestGuard(unittest.TestCase):
    def test_clip_exact_and_invalid(self):
        e = Envelope(Q(0),Q(5),Q(0),Q(0),Q(0),Q(1,2))
        for sign in (-1,1):
            g = decide([e],[sign/64],.5,0)
            self.assertEqual(g.branches,((sign,Q(1,320),Q(1,320)),))
            self.assertGreater(g.protect(sign)*sign,0.)
            self.assertLessEqual(Q(abs(g.protect(sign))),Q(1,320))
            self.assertEqual(g.protect(-sign),0)
            self.assertEqual(g.protect(sign*.001),sign*.001)
            self.assertEqual(g.protect(float("nan")),0.)
        self.assertEqual(decide([e],[0],.5,0).status,"ambiguous")
        self.assertEqual(decide([e,e],[.005,-.005],.5,0).status,"empty")
        with self.assertRaises(ValueError):
            decide([e],[.005],.25,0)
        with self.assertRaises(ValueError):
            decide([e],[.005],.5,-1)

    def test_explicit_witnesses(self):
        # A quadratic temporal model. Generate every sign corner of admitted
        # value, slope, curvature and observation errors for two channels.
        eps = Q(1,2**20)
        h = Q(1,8)
        env = [Envelope(Q(1,2),Q(j,4),eps,4*eps,Q(1,2),h) for j in (1,-2)]
        for i in range(-6,7):
            t = Q(i,2**11)
            for masks in product((-1,1),repeat=8):
                y = []
                for e,(a,b,c,d) in zip(env,(masks[:4],masks[4:])):
                    value = (e.value+e.radius0*a+(e.slope+e.radius1*b)*t
                             +e.curvature*t*t*c/2 + eps*d)
                    self.assertEqual(Q(float(value)),value)
                    y.append(float(value))
                g = decide(env,y,h,eps)
                self.assertTrue(g.contains(t))
                for candidate in (-1.,1.):
                    action = g.protect(candidate)
                    self.assertTrue(t*action>=0 and abs(Q(action))<=abs(t))

    def test_nonconverged_weights(self):
        check_domain()
        # F(x,y,t) = 1/2 + (x-t/4)/8 + (y+t/8)/16.
        points = np.array([[0.,0.],[.125,.25],[-.125,.125]])
        weights = np.array([.75,.5,-.2])
        tangent = np.array([.5,-.25,.125])
        v = np.tile([.25,-.125],(3,1))
        mat = .5+points[:,0]/8+points[:,1]/16
        e = certify(points,v,mat,weights,tangent,np.zeros(2),.0625,budget(True))
        self.assertLessEqual(abs(e.value-Q(1,2)),e.radius0)
        self.assertLessEqual(abs(e.slope+Q(3,128)),e.radius1)
        points[0,0] = 1.
        with self.assertRaises(ValueError):
            certify(points,v,mat,weights,tangent,np.zeros(2),.0625,budget(True))

    def test_deployment_only(self):
        h = 1/32
        t = h/64
        x = h*np.arange(-18,19)
        P = np.stack(np.meshgrid(x,x),axis=-1)
        V = np.broadcast_to(np.array([.25,0.]),P.shape)
        C = .5+P[...,0]/8
        q = np.column_stack([x[14:22],np.zeros(8)])
        args = (P,V,C,q,h,budget(True))
        for sign in (-1,1):
            obs = .5+(q[:,0]-sign*t/4)/8
            status,d = safe_step(*args,obs)
            self.assertTrue(status=="move" and isfinite(d) and 0<sign*d<=t)
            self.assertEqual(safe_step(*args,obs,proposal=-sign)[1],0.)
            self.assertEqual(safe_step(*args,obs,eps=.01)[1],0.)
        self.assertEqual(safe_step(*args,obs[:-1]),("invalid",0.))
        self.assertEqual(safe_step(np.zeros_like(P),*args[1:],obs),("invalid",0.))


if __name__=="__main__":
    unittest.main()
