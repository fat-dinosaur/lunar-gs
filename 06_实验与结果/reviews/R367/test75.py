"""只使用人工输入。独立检查四查次数、端点资格、平局和跨罚顺序。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'))
import match74 as base
import patch75 as api


def vote(values,policy='endpoints',d=100.):
    calls = []
    def lookup(dx):
        calls.append(np.asarray(dx).item())
        return np.array([float(values[len(calls)-1])])
    _,_,valid,disp,score = api._vote(np.array([d]),lookup,policy)
    assert calls[:3] == [0.,-1.,1.] and len(calls)==4
    return calls[-1],valid.item(),disp.item(),score.item()


def fixture():
    # 各整列为零均值的两个正交向量的线性组合。整数候选成像分数 a_d/sqrt(7)。
    u = np.array([1.,-1,0,0,0,0,0])/np.sqrt(2.)
    v = np.array([0.,0,1,-1,0,0,0])/np.sqrt(2.)
    x = 170
    left = np.full((7,180),.5)
    left[:,x] += .4*u
    d = x-np.arange(left.shape[1])
    a = np.where(d<=100,.79,np.where(d==101,.80,.82))
    right = .5+.4*(u[:,None]*a+v[:,None]*np.sqrt(1.-a*a))
    valid = np.ones_like(left,bool)
    raw = np.full_like(left,np.nan)
    raw[3,x] = 100.
    bank = np.full((*raw.shape,4),np.nan)
    bank[...,0] = raw
    p = base.Problem(left,right,valid,valid,bank,np.isfinite(bank),raw)
    return base.with_field(p,raw+1), (3,x)


class Tests(unittest.TestCase):
    def test_ties_and_texture(self):
        self.assertEqual(vote([.7,.7,.7,.7]),(-.5,True,99.,.7))
        self.assertEqual(vote([.7,.3,.7,.7]),(0.,True,100.,.7))
        self.assertEqual(vote([.7,.2,.9,.91]),(.5,True,100.5,.91))
        self.assertEqual(vote([.7,.2,.9,.7],'admit'),(0.,True,101.,.9))
        self.assertEqual(vote([-2]*4),(0.,False,100.,-2.))
        self.assertEqual(vote([-.6,-.5,-.1,-.2]),(.5,False,101.,-.1))
        self.assertEqual(vote([.3,-2,.4,.2]),(.5,True,101.,.4))
        self.assertEqual(vote([.3,.9,-2,.3],d=.5),(0.,True,.5,.3))
        self.assertEqual(vote([.3,.5,.9,.9]),(.5,True,101.,.9))
        self.assertFalse(vote([.3,.5,.9,.3],'strict')[1])
        for mode in api.POLICIES:
            shift,valid,d,score = vote([.8,.4,.6,.85],mode)
            self.assertTrue(valid)
            self.assertAlmostEqual(shift,1/6)
            self.assertAlmostEqual(d,100+1/6)
            self.assertEqual(score,.85)

    def test_crossing_and_budget(self):
        p,ix = fixture()
        for mode in api.POLICIES:
            trace = {}
            with patch.object(api,'_query',wraps=api._query) as spy:
                out = api.match(p,policy=mode,details=True,audit=trace)
                self.assertEqual(sum(k.args[3].size for k in spy.call_args_list),392)
                self.assertEqual(spy.call_count,8)
            self.assertEqual(out.counts['samples'],392)
            self.assertEqual(out.disparity[ix],100. if mode=='strict' else 101.)
            if mode == 'strict':
                self.assertEqual(out.winner[ix],-1)
            else:
                self.assertEqual(out.winner[ix],0)
                self.assertFalse(trace['penalized'][ix][0])  # 恰差 1
                self.assertTrue(trace['entered'][ix][4])
                self.assertEqual(trace['estimate'][ix][4],102.)
                self.assertAlmostEqual(trace['adjusted'][ix][4],.82/np.sqrt(7)-2/49)
                self.assertAlmostEqual(trace['score'][ix][0],.8/np.sqrt(7))
                self.assertEqual(trace['delta'][ix][4], .5 if mode=='endpoints' else 0.)
        # 反向切换，场槽中心在罚区，提交值回到免罚边界。
        p.candidates[ix][4] = 102.
        scores = iter([.71,.5,.6,.71,.7,.8,.6,.78])
        with patch.object(api,'_query',side_effect=lambda *args: np.array([next(scores)])):
            trace = {}
            out = api.match(p,policy='endpoints',details=True,audit=trace)
            self.assertTrue(trace['left'][ix][4])
            self.assertEqual(out.disparity[ix],101.)
            self.assertEqual(out.winner[ix],4)

    def test_no_rejection_or_extra_taps(self):
        rng = np.random.default_rng(367)
        a = rng.random((19,241))
        b = np.roll(a,-75,axis=1)
        z = np.where(np.indices(a.shape)[1] >= 90,75.25,np.nan)
        r = np.ones(a.shape,bool)
        r[9,111] = False
        p = base.with_field(base.photo_candidates(a,b,valid_right=r,original=z),z+3.)
        s = rng.uniform(-.6,.6,(*a.shape,2))
        s[3::4,::6] = np.nan
        legacy = base.match(p,s,details=True,block=137)
        for mode in api.POLICIES:
            trace = {}
            with patch.object(api,'_query',wraps=api._query) as q:
                now = api.match(p,s,policy=mode,details=True,audit=trace,block=241)
                self.assertEqual(sum(k.args[3].size for k in q.call_args_list),196*p.usable.sum())
            self.assertEqual(now.counts['lost'],0)
            np.testing.assert_array_equal(np.isfinite(trace['samples']).all(-1),p.usable)
            np.testing.assert_array_equal(legacy.zeroed,now.zeroed)
            if mode == 'strict':
                for field in ('disparity','winner','reason'):
                    np.testing.assert_array_equal(getattr(legacy,field),getattr(now,field))
                self.assertEqual(legacy.counts,now.counts)
        with self.assertRaises(ValueError):
            api.match(p,policy='unregistered')


if __name__ == '__main__':
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    unittest.main(verbosity=2)
