"""Single-thread offline checks for the registered R201 construction."""
from itertools import product
from pathlib import Path
import math
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import theory as t
import render as r
import score as s
import analysis as a
import certificate as cert


class Test(unittest.TestCase):
    def test_geometry(self):
        np.testing.assert_allclose(np.linalg.norm(t.V,axis=1),1,atol=1e-14)
        row = t.central()
        for i in range(2):
            self.assertAlmostEqual(t.angle(t.S[i],t.V[i]),row[f"A{i+1}_phase"],9)
        self.assertLess(t.ERRORS[0],1e-8)
        self.assertGreater(t.ERRORS[1],.6)
        self.assertLess(.16*max(np.linalg.norm(t.SUN,axis=1)),.25)
        self.assertLess(.16*max(np.linalg.norm(t.VIEW,axis=1)),.066)

    def test_gradients(self):
        for i in range(2):
            def light(p):
                normal = t.normalize(np.r_[-p,1.])
                L,M = normal@t.S[i],normal@t.V[i]
                lam,ls = L/t.S[i,2],L/(L+M)*(t.S[i,2]+t.V[i,2])/t.S[i,2]
                return np.array([lam,ls,(lam+ls)/2])
            for j in range(2):
                h = np.eye(2)[j]*1e-5
                derivative = (light(h)-light(-h))/(2e-5)
                np.testing.assert_allclose(derivative,t.GRAD[:,i,j],rtol=0,atol=4e-10)

    def test_linear(self):
        result = t.theory()
        var = result["LS_variance_ratio_at_threshold"]
        np.testing.assert_allclose(t.corr(t.G,t.BASIS.T@np.diag([var,1])@t.BASIS),.96,atol=1e-14)
        self.assertAlmostEqual(t.corr(t.G,np.eye(2),result["LS_material_sd_over_slope_sd"]**2),.96,13)
        with self.assertRaises(ValueError):
            t.corr(t.G,np.eye(2),0.,[.1,.1])

    def test_certificate(self):
        result = cert.verify()
        self.assertLess(float(cert.F(result["upper_strict"])),.96)
        self.assertGreater(float(cert.F(result["facet20"][0])),.96)
        rho = a.summarize()["envelope.json"]["ring_numeric"]
        lo,hi = map(cert.F,result["cone_r_half"])
        self.assertLess(lo,rho)
        self.assertLess(rho,hi)

    def test_independent_inverse_and_shading(self):
        # Bisection for z = h(image + view*z). Evaluate the actual normal dot products.
        params = r.scene(4,(3,1))
        values,h,_ = r.render(params,3)
        delta,weights = r.footprint(3)
        for i,m,j in product((0,1),(0,1,2,4),(0,50)):
            integral = np.zeros(3)
            for shift,weight in zip(delta,weights,strict=True):
                y = r.ANCHORS[j]+shift-h[m,j]*t.VIEW[i]
                lo,hi = -2.,2.
                for _ in range(55):
                    mid = (lo+hi)/2
                    x = y+mid*t.VIEW[i]
                    if mid>r.field(x,params):
                        hi = mid
                    else:
                        lo = mid
                theta = r.FREQ*t.BASIS@x+params[0]
                p = t.BASIS.T@(params[1]*np.cos(theta))
                normal = t.normalize(np.r_[-p,1.])
                L,M = normal@t.S[i],normal@t.V[i]
                lamp = L/t.S[i,2]
                ls = L/(L+M)*(t.S[i,2]+t.V[i,2])/t.S[i,2]
                integral += weight*.10*(1+.12*sum(np.sin(theta)))*np.array([lamp,ls,(lamp+ls)/2])
            np.testing.assert_allclose(integral,values[0,:,1,m,j,i],rtol=0,atol=1e-14)

    def test_thresholds_and_transfers(self):
        c = np.zeros((2,5))
        c[0,0]=c[1,2]=.99
        c[1,0]=c[0,2]=.96
        ok = np.ones_like(c,dtype=bool)
        h = np.zeros((5,85))
        self.assertEqual(s.choose(c,ok,h)[0]["outcome"],"mixed")
        ok[1,0] = False
        self.assertEqual(s.choose(c,ok,h)[0]["reason"],"no_transfer")
        ok[:,:] = True
        c[0,3],c[1,3] = 1.,.96
        self.assertEqual(s.choose(c,ok,h)[0]["reason"],"surface")
        ok[0,:] = False
        self.assertEqual(s.choose(c,ok,h)[0]["reason"],"no_training")

    def test_degeneracy(self):
        y,_,_ = r.render(r.scene(4,(3,1)),3)
        self.assertLess(np.max(abs(y[1,:,0,0]-.10)),1e-14)
        self.assertTrue(np.all(np.isnan(s.phase_scores(y)[0][:,1,:,0,0])))
        np.testing.assert_array_equal(y[1,:,:,1],y[0,:,:,1])

    def test_accounting(self):
        rows = a.load("decision.csv")
        self.assertEqual(len({tuple(x[k] for k in ("j","ratio","material","law","mode")) for x in rows}),1296)
        self.assertEqual(len(a.load("scores.csv")),6480)
        for m in s.MODES:
            z = [x for x in rows if x["mode"]==m]
            self.assertEqual(sum(x["outcome"] in s.OUTCOMES for x in z),432)
        g = [x for x in rows if x["mode"]=="raw" and x["material"]=="sines" and x["law"]=="LS"]
        self.assertEqual(sum(x["a"]==x["b"]=="up4" and x["true_hit"]=="1" for x in g),12)

    def test_shift_symmetry(self):
        for ratio in t.RATIOS:
            self.assertAlmostEqual(a.shifted(ratio)["4"],a.shifted(ratio,-.12)["-4"],13)


if __name__=="__main__":
    unittest.main(verbosity=2)
