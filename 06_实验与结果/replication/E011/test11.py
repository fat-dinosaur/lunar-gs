"""Small development-only checks. No real images, held-out inputs or formal draw."""
from pathlib import Path
import tempfile
import unittest

from contract11 import (INPUT_SIZE, OUTPUT_SIZE, OUTPUTS, np, pack_input, pack_output,
                        resume, sha, unpack_input, unpack_output)
from generate11 import DETECTOR, M, N, NODES, X, exact_boxes, generate, projected, sensor
from score11 import exact_tail, performance


class TestWorld(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(195173)
        self.mat=self.rng.integers(0,4097,size=(N,NODES),dtype=np.int64)
        self.h=(12*np.clip(X,-10,10)+np.arange(N,dtype=np.int64)[:,None])

    def test_integral_by_explicit_overlap(self):
        for s in (-1,1):
            for d in (-8,-1,3,8):
                u=projected(self.h,s,d)
                for row in (1,17,32):
                    for j in (0,23,511,NODES):
                        i,k=divmod(j,16)
                        # Final knot belongs to the last cell.
                        if i==len(X)-1:
                            i,k=i-1,16
                        h=int(self.h[row,i])*(16-k)+int(self.h[row,i+1])*k
                        self.assertEqual(int(u[row,j]),(int(X[i])*16+k)*128+s*h+16*d)
                z=exact_boxes(u,self.mat)
                for j,(a,b) in enumerate(zip(DETECTOR[:-1],DETECTOR[1:],strict=True)):
                    overlap=np.maximum(0,np.minimum(u[:,1:],b)-np.maximum(u[:,:-1],a))
                    np.testing.assert_array_equal(overlap.sum(1),M)
                    np.testing.assert_array_equal(z[:,j],(overlap*self.mat).sum(1))

    def test_flat_sensor_extrema(self):
        for v in (0,1,4095,4096):
            for noise in (-4,4):
                rendered,clean=sensor(self.h,self.mat*0+v,(-8,8),
                                      np.full((2,N,N),noise,dtype=np.int64))
                np.testing.assert_array_equal(clean,M*v)
                np.testing.assert_array_equal(rendered,min(4096,v+int(noise==4)))
        wrong=self.h.copy()
        wrong[0,2]=wrong[0,1]+17
        with self.assertRaises(ValueError):
            projected(wrong,1,3)

    def test_anonymous_identity(self):
        examples=list(generate(bytes(range(32)),0))
        self.assertEqual(len({a[0] for a in examples}),8)
        self.assertEqual(examples[-1][1],examples[-2][1])
        for k,raw,name,t,b,r,shift,square in examples:
            c,z=unpack_input(raw)
            self.assertEqual(len(raw),INPUT_SIZE)
            self.assertEqual(pack_input(c,z),raw)
            self.assertGreater((r<=3).sum(),0)
            self.assertGreater(((r>=11)&(r<=13)).sum(),0)
            out=performance(t/64.,z,t,r)
            self.assertEqual(out["depth_error_m"],0.)
            self.assertEqual(out["harmed"],0)
            if name=="null":
                self.assertEqual(out["changed"],0)
            with self.assertRaises(ValueError):
                unpack_input(raw[:-1])

    def test_commitments_and_tail(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"test"
            b=pack_output({m:np.zeros((N,N),dtype=np.float64) for m in OUTPUTS})
            self.assertEqual(pack_output(unpack_output(b)),b)
            self.assertEqual(len(b),OUTPUT_SIZE)
            self.assertEqual(resume(p,b),sha(b))
            self.assertEqual(resume(p,b),sha(b))
            with self.assertRaises(ValueError):
                resume(p,b[:-1]+b"x")
        self.assertGreater(exact_tail(40,64),.025)
        self.assertLess(exact_tail(41,64),.025)
        self.assertEqual(exact_tail(0,64),1.)


if __name__=="__main__":
    unittest.main()
