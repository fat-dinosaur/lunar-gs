"""人工计数、保护、中心错位及空行反例。"""
from pathlib import Path
import sys
import unittest

import numpy as np

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]/"04_月球数据/通用立体验证"))
import score86 as s


class Cases(unittest.TestCase):
    def test_threshold(self):
        a=np.array([0.,1.e-6,.4999,.5,1.])
        self.assertEqual(s.num(np.isfinite(s.selected(np.ones(5),a,"half"))),2)
        self.assertEqual(s.num(np.isfinite(s.selected(np.ones(5),a,"native"))),3)

    def test_saturation(self):
        mask=np.ones(6,bool)
        q=s.counts(np.array([90,110,201,-1,np.nan,7.]),np.array([100,100,100,100,100,np.nan]),mask)
        self.assertEqual((q["pass10"],q["ref"],q["lost"],q["cap100"]),(2,5,1,64.))
        self.assertEqual((q["too_near"],q["too_far"]),(1,1))

    def test_motion(self):
        truth=np.full(4,1000.)
        direct=np.array([1030.,970.,990.,1040.])
        a=np.array([1000.,970.,956.,1040.])
        b=np.array([1030.,1000.,990.,1010.])
        v=s.migration(a,b,direct,truth,np.ones(4,bool))
        self.assertEqual(v[0]["lose_wrong_centre"],1)
        self.assertEqual(v[0]["gain"],1)
        self.assertEqual(v[1]["gain_wrong_centre"],2)
        self.assertEqual(s.paired(a,b,truth,np.ones(4,bool))["net"],2)

    def test_horizontal(self):
        y=s.offset(np.array([[100.,101.,102.,103.,120.],[100.,99.,98.,97.,80.]]),"x4")
        self.assertEqual(y.tolist(),[[20.],[-20.]])
        q=s.counts(np.array([[-.1],[0.]]),y,np.ones_like(y,bool))
        self.assertEqual((q["erased"],q["reversed"]),(1,1))
        q=s.counts(np.array([np.nan,0]),np.array([35.,10]),np.ones(2,bool))
        self.assertEqual((q["strong"],q["lost_strong"],q["erased"]),(1,1,0))

    def test_protection(self):
        v={(a,k):dict(pass10=4,missing=0,lost=0,cap100=6.,raw=6.)
           for a in ("free","dual") for k in ("all","H","O")}
        self.assertEqual(s.decision(v,"free")["failed"],["strict_h"])
        v["dual","H"]["pass10"]=5
        v["dual","O"]["pass10"]=3
        self.assertEqual(s.decision(v,"free")["failed"],["protect_o"])
        v["dual","O"]["pass10"]=4
        v["dual","all"]["raw"]=7.
        self.assertTrue(s.decision(v,"free")["with_cap"])
        self.assertFalse(s.decision(v,"free")["with_raw"])

    def test_empty(self):
        B=s.pre.B
        op={k:np.zeros(B) for k in ("image","alpha","z")}
        status=s.pre.rows_check(dict(xyz=np.ones((1,3)),alpha=np.ones(1)*.96,gray=np.ones(1)),
                  op,(np.array([[1024.,66.5]]),np.eye(2)[None]*100.,np.array([[.1,.1]])))
        self.assertEqual(status["tested_hits"],0)

    def test_signed_disparity(self):
        self.assertGreater(s.FB/(-40.+s.DELTA),0.)
        self.assertEqual(s.FB/(-40.+s.DELTA),4161.221*176.252/169.059)
        q=s.paired(np.array([100.,np.nan]),np.array([np.nan,100.]),np.array([100.,100.]),np.ones(2,bool))
        self.assertEqual((q["gain"],q["lose"],q["net"],q["common"]),(1,1,0,0))


if __name__=="__main__":
    unittest.main()
