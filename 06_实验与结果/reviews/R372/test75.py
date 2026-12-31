"""E075 人工入口检查。无照片、场或评价数据文件。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'05_算法代码/ellipsoid_gs'))
import predict75 as driver
import predict75_match as m
import predict75_fields as f
import numpy as np
import cv2

old = driver.old
eq = np.testing.assert_array_equal


class Checks(unittest.TestCase):
    def test_bounds(self):
        v,q = f.median_target(dict(rho=np.array([.1,.6,.7,.8,np.nan]),
                    lo=np.array([-.9,.8,.2,.2,.3]),hi=np.array([.99,.96,.5,.2,.3+1.e-11])))
        self.assertAlmostEqual(v,.65)
        np.testing.assert_allclose(q[:3],[.65,.80000016,.4999997],atol=1.e-13,rtol=0)
        self.assertTrue(np.isnan(q[3:]).all())

    def test_entity(self):
        cam = dict(width=1281,height=385,fx=1600.,fy=1600.,cx=640.,cy=192.,base=.3)
        s = dict(xyz=np.array([[0,0,4],[.4,.1,5],[0,.25,7]],'f4'),
                 quat=np.array([[1,0,0,0]]*3,'f4'),
                 scale=np.array([[.01,.02,.015],[.02,.005,.012],[.01,.01,.03]],'f4'),
                 id=np.arange(3),parent=np.full(3,-1),born=np.zeros(3,int),
                 gray=np.ones(3,'f4')*.3,alpha=np.ones(3,'f4')*.6)
        med,x,act = f.median_field(s,cam)
        C,P = f.rays.decode(s),f.rays.decode(x)
        check = f.median_check(s,C,x,P,cam,dict(id=s['id'],**act),
                                f.ref.spectrum_check(s,C,cam),med)
        self.assertTrue(check['passed'],check)
        for eye in (0,1):
            for clip in (False,True):
                a = f.rays.screen(s,C,cam,eye,clip)[1]
                b = f.rays.screen(x,P,cam,eye,clip)[1]
                self.assertLess(np.max(f.ref.norm(a-b)/np.maximum(1.,f.ref.norm(a))),1.e-4)

    def test_control(self):
        a = np.random.default_rng(372).uniform(size=(23,180))
        b = np.roll(a,-77,1)
        d = np.where(np.indices(a.shape)[1]>80,77.125,np.nan)
        p = old.match.with_field(old.match.photo_candidates(a,b,original=d),d+.5)
        s = np.zeros((*a.shape,2))
        s[::2,:,0] = .035
        s[::4] = np.nan
        orig,tr,samples = old.Capture(p).run(p,s)
        r,log,taps = m.Capture(p).run(p,s,'strict')
        eq(m.fallback(p,r,'strict')[0],old.fallback(p,orig))
        for k in ('disparity','winner','reason','zeroed'):
            eq(getattr(r,k),getattr(orig,k))
        self.assertEqual(orig.counts,r.counts)
        self.assertEqual(old.signature(**taps),old.signature(**samples))
        self.assertEqual(old.signature(**tr),old.signature(mid=log['samples'][...,0],
            estimate=log['estimate'],score=log['score'],peak=log['eligible']))
        for mode in ('admit','endpoints'):
            t,q,z = m.Capture(p).run(p,s,mode)
            m.fallback(p,t,mode)
            eq(log['samples'][...,:3],q['samples'][...,:3])
            eq(z['xr'][:,:3],taps['xr'][:,:3])
            self.assertEqual(t.counts['samples'],r.counts['samples'])

    def test_denominator(self):
        bank = np.array([[[70.,70.,90.]]*7])
        usable = np.ones_like(bank,bool)
        usable[0,-1] = False
        def case(w,d,fb):
            return dict(d=np.array([d]),winner=np.array([w]),fallback=np.array([fb]),
                        zeroed=np.array([[True,False,False,False,False,False,True]]),
                        slopes=np.zeros((1,7,2)))
        a = case([0,0,0,-1,-1,0,-1],[70,70,70,70,np.nan,70,70],[-1,-1,-1,0,-1,-1,0])
        b = case([1,2,-1,0,-1,0,-1],[70,90,70,70,np.nan,70.2,70],[-1,-1,0,-1,-1,-1,0])
        c = m.change(bank,usable,a,b)['usable']
        self.assertEqual([c[k] for k in ('n','swap','distinct','coincident','gt1','gt01',
                          'same_slot_move','both_missing','win_to_fallback','fallback_to_win')],
                         [6,2,1,1,1,2,1,1,1,1])


if __name__ == '__main__':
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    unittest.main(verbosity=2)
