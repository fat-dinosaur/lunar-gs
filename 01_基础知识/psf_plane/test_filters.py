"""Regression for fixed-width Rational inputs. The certificate runner needs no NumPy."""
from fractions import Fraction as F
import unittest
import warnings

import numpy as np

if __package__:
    from .filters import violations
else:
    from filters import violations


class ExactInputs(unittest.TestCase):
    def setUp(self):
        self.enterContext(np.errstate(over="raise",invalid="raise"))
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("error",RuntimeWarning)

    def test_r058_constant_field(self):
        a,b=2**20-1,2**20+1
        u,v=(F(np.int64(k),np.int64(2*k+1)) for k in (a,b))
        eps=F("0.00001")
        for k in (a,b):
            self.assertLess(abs(F(k,2*k+1)-F(1,2)),eps)
        row=[u]*9
        row[5]=v
        self.assertEqual(list(violations([row],[row],4,"0.00001")),[])

    def test_noise_at_strict_boundary(self):
        # Isolate the tolerance bug by using pure Python fractions for every pixel.
        n=2**50+1
        eps=F(np.int64(1),np.int64(n))
        limit=F(".007001482")+F("4.322766")/n
        for delta in (0,F(-1,10**24),F(1,10**24)):
            row=[0]*9
            row[5]=2*(limit+delta)
            got=list(violations([row],[row],4,eps))
            self.assertEqual(got,[] if delta<=0 else [("row",1,0,4,limit+delta,limit)])

    def test_index_and_mixed_differences(self):
        # Include unsigned index types which can promote 2*m to floating point.
        base=[[int((i+j)%3==0) for i in range(11)] for j in range(3)]
        expected=list(violations(base,base,4,0))
        self.assertEqual({r[0] for r in expected},{"row","center","forward"})
        for dtype in (np.int8,np.int64,np.uint64):
            patch=np.array(base,dtype=dtype)
            got=list(violations(patch,patch,dtype(4),dtype(0)))
            self.assertEqual(got,expected)
            for _,_,j,i,value,limit in got:
                for x in (j,i,value.numerator,value.denominator,limit.numerator,limit.denominator):
                    self.assertIs(type(x),int)
        for bad in (4.5,np.uint64(2**64-1),np.int64(-1)):
            with self.assertRaises(ValueError):
                list(violations(base,base,bad))


if __name__=="__main__":
    unittest.main(verbosity=2)
