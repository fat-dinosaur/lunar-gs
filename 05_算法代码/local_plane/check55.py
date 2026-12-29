"""Analytic and constructive E055 checks. No external data."""
import unittest
import numpy as np
from read55 import (WINDOW, CRESCENT, STEP, MID, median, sample, strips, evidence,
                    switches, evaluate_neighbours, gather, average, atlas, OLD)

class Verify(unittest.TestCase):
    def test_border(self):
        valid=np.ones((2,3),bool)
        idx=atlas(valid)
        ids,m=gather(np.array([0]),np.array([0]),idx,valid)
        self.assertEqual(m.sum(),4)
        np.testing.assert_equal(ids[m],[0,1,3,4])
        self.assertEqual([len(x) for x in CRESCENT],[13,7,13,7,0,7,13,7,13])
        for i,a in enumerate(CRESCENT):
            self.assertTrue((abs(a-STEP[i]).max(axis=1)>3).all())
    def test_interpolation(self):
        photo=np.arange(12.).reshape(3,4)
        valid=np.ones_like(photo,dtype=bool)
        ok,v=sample(photo,valid,np.array([1,0,1]),np.array([2,1,3]),np.array([.5,2,0]))
        self.assertEqual(v[0],5.5)
        np.testing.assert_equal(ok,[True,False,False])
        valid[1,2]=False
        self.assertFalse(sample(photo,valid,np.array([1]),np.array([2]),np.array([.5]))[0][0])
    def test_switch(self):
        # The right photo exactly matches d=8, the conflicting center proposes d=4.
        rng=np.random.default_rng(55001)
        left=rng.random((11,40))
        photo=np.stack([left,np.roll(left,-8,axis=1)])
        ok=np.ones_like(photo,dtype=bool)
        y,x=np.array([5]),np.array([24])
        p=np.full((1,9),4.)
        p[:,[0,3]]=8.
        g=np.zeros((1,9,2))
        keep=(p==4)
        res={'G':np.array([4.]),'J':np.array([4.])}
        change=switches(photo,ok,y,x,p,g,np.ones_like(p),keep,keep,res)
        self.assertTrue(change[0])
        self.assertEqual(res['N'][0],8.)
        self.assertEqual(res['V'][0],4.)
        p[0,3]=4.
        keep=(p==4)
        change=switches(photo,ok,y,x,p,g,np.ones_like(p),keep,keep,res)
        self.assertFalse(change[0])
        self.assertEqual(res['U'][0],8.)
        self.assertEqual(res['N'][0],4.)
        # Painted-over intersection must not affect the adjacent left test crescent.
        original=evidence(photo,ok,y,x,p,g,0,False)
        photo[0,2:8,21:27]=0.
        np.testing.assert_equal(evidence(photo,ok,y,x,p,g,0,False),original)
        photo[:]=.25
        self.assertFalse(np.isfinite(evidence(photo,ok,y,x,p,g,0,False)).any())
    def test_consistency(self):
        x=np.array([[1.,4.,2.,3.,5.]])
        self.assertEqual(median(x,np.array([[1.,1.,1.,1.,0.]]))[0],2.)
        ids=np.arange(9).reshape(1,9)
        a=10.+.15*STEP[:,0]-.2*STEP[:,1]
        g=np.tile([.15,-.2],(9,1))
        results,p,_,w,keep,both,_,iw=evaluate_neighbours(a,a,a,g,ids,ids>=0)
        self.assertTrue((keep&both).all())
        np.testing.assert_allclose(p,10.)
        np.testing.assert_allclose(iw,10.)
        self.assertAlmostEqual(results['J'][0],10.)
        # One foreground ray among eight conflicting neighbours.
        b=np.full(9,18.)
        b[MID]=10.
        results,p,_,w,keep,both,_,iw=evaluate_neighbours(b,b,b,g*0,ids,ids>=0)
        self.assertEqual(results['M'][0],18.)
        self.assertEqual(results['G'][0],10.)
        self.assertEqual(results['WL'][0],10.8)
        self.assertTrue(10.<results['K'][0]<10.8)
    def test_constant(self):
        board=np.full((12,18),4.)
        valid=np.ones((2,*board.shape),bool)
        mask=valid[0].copy()
        mask[4,8:11]=False
        fit=np.zeros((mask.sum(),3,20))
        old={k:board[mask] for k in OLD}
        chunks=strips(valid.astype(float),valid,board,mask,mask,fit,old,batch=13)
        for key in 'N U J K V Y WL GL D PL H M'.split():
            np.testing.assert_allclose(chunks[key],4.)
        self.assertFalse(chunks['switched'].any())

if __name__=='__main__':
    unittest.main()
