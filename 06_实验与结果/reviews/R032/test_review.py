"""Additional cross-checks for the independent implementations."""
from fixed import F, content, json
import unittest
from random import Random
from itertools import product
import numpy as np

from blur import witness
from boxes import compare, left_points
from crosstalk import T, Q, CAP, N, groups, raster, propagate, tighten, data, outer


class Review(unittest.TestCase):
    def test_negative_witness(self):
        for key in ("shift","height","missing","data","bias","optics"):
            pkt = json.loads(content("proof.json"))
            p = pkt["witnesses"][0]
            obs = [list(map(F,line)) for line in pkt["data"]]
            if key == "shift":
                p["shift"] = "1/3"
            elif key == "height":
                p["parts"][2][2] = "4"
            elif key == "missing":
                p["parts"] = p["parts"][24:]
            elif key == "data":
                obs[0][0] = F(0)
            elif key == "bias":
                p["bias"][0] = "1/20"
            else:
                p["actual"][1] = "3/8"
                p["extra"] = "1/4"
            with self.assertRaises(AssertionError):
                witness(p,obs)

    def test_symmetric_integer_scan(self):
        # Feed independent nontrivial rational groups to the general scalar
        # inequalities, then compare all open gaps and points of the vector sweep.
        rng = Random(320271)
        for _ in range(3):
            A,B = [np.array([[2*i-1,2*(i+w)-1,w,lower+w,w*Q-lower]
                             for i,w,lower in [(rng.randrange(4), rng.choice([1,2,4]),
                                                rng.choice([0,200,3800,4094])) for _ in range(7)]]).T
                   for k in range(2)]
            def pair(g):
                l,r,n,u,v = map(int,g)
                return F(l,2),F(r,2),F(n)-F(v,Q),F(u,Q)
            slots = raster(A,B)
            for x in (0,1,2,4,32):
                cuts = []
                for a,b,s in ((A,B,F(-1,2)), (B,A,F(1,2))):
                    for u,v in product(a.T,b.T):
                        _,span,_,_ = compare(pair(u),pair(v),s,-s,F(1,4),F(),F(),F(x))
                        if span:
                            cuts.append(span)
                keep = left_points(cuts,F(4))
                expected = np.zeros(slots.shape[1],bool)
                for l,r in keep:
                    expected[int(2*(CAP+T*l)):int(2*(CAP+T*r))+1] = True
                np.testing.assert_array_equal(expected,slots[x])

    def test_chain_dilation(self):
        sample = np.zeros((N,4*CAP+1),bool)
        sample[0,2*CAP] = True
        sample[1:] = True
        out = propagate(sample)
        for i in range(N):
            np.testing.assert_array_equal(out[i],np.abs(np.arange(-2*CAP,2*CAP+1)) <= i*128)
        sample[-1,:] = False
        self.assertFalse(propagate(sample).any())

    def test_coupling(self):
        rng = Random(320271)
        for _ in range(50):
            unknown = [F(rng.randrange(1001),1000)*Q for _ in range(8)]
            obs = [int((a+6*b+c)/8+F(1,2)) for a,b,c in zip(unknown,unknown[1:],unknown[2:])]
            codes = np.array(obs)[None,None,:]
            prev = outer(codes, Q//4+1)
            for n in range(1,9):
                lo,hi = tighten(codes,n)
                self.assertTrue((lo>=prev[0]).all() and (hi<=prev[1]).all())
                self.assertTrue(all(a<=v<=b for a,v,b in zip(lo.ravel().tolist(),
                                                             unknown[1:-1],hi.ravel().tolist())))
                prev = lo,hi

    def test_mask_overlap(self):
        totals = []
        for seed in (126037,126067,126089):
            y,z,raw,img = data(seed)
            clean = np.array([int(v*Q+F(1,2)) for v in y.ravel()]).reshape(y.shape)
            masks = []
            for low,high in (outer(clean,1), tighten(img)):
                us = []
                for row in range(N):
                    slots = propagate(raster(*(groups(low[k,row],high[k,row]) for k in (0,1))))
                    us.append(~slots[:,2*CAP:].any(axis=1))
                masks.append(np.array(us))
            np.testing.assert_array_equal(*masks)
            totals.append(int(masks[0].sum()))
        self.assertEqual(totals,[378,376,386])


if __name__ == "__main__":
    unittest.main(verbosity=2)
