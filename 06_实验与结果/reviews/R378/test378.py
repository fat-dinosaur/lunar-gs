"""Synthetic tests, CPU only, no live sources."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import score378 as s
import archive76 as a


class Review(unittest.TestCase):
    def test_alpha(self):
        z=np.array([8.,0.,1.,1.,1.,1.,1.,np.nan])
        alpha=np.array([1.,1.,.5,.01,0.,1.001,np.nan,1.])
        d=s.disparity(z,alpha)
        np.testing.assert_array_equal(np.isfinite(d), [1,0,1,1,0,0,0,0])
        self.assertEqual(d[0],s.geometry.FB/8)
        self.assertEqual(s.n(np.isfinite(s.disparity(z,alpha,True))),2)

    def test_support(self):
        z=np.full((9,11),8.)
        q=np.ones_like(z,bool)
        q[4,1]=False
        p=s.r.Panel(roi=q,q=q,terrain=q,old_d_px=64/z,ref_d_px=64/z,ref_z_m=z,
                    fb_px_m=64,pooled_e073=False)
        ix=s.support(p)
        self.assertEqual(len(ix["edge_fine"][0]),62)  # endpoints only
        self.assertEqual(len(ix["h_x4"][0]),25)     # gap breaks a whole straight segment
        v=z.copy()
        v[0,4]=np.nan
        self.assertEqual(np.isnan(s.sample(v,ix["edge_fine"])).sum(),2)

    def test_gross_turnover(self):
        t=np.zeros(5)
        p=s.pair(np.array([1.,2.,np.nan,2.,np.nan]),np.array([2.,1.,2.,np.nan,np.nan]),t)
        self.assertEqual([p[k] for k in ("added","lost","neither","fixed_gt1m","introduced_gt1m",
                                         "new_gt1m","lost_gt1m")],[1]*7)
        self.assertEqual(p["gain_mm"],0.)
        row=s.single(np.array([.125,np.nan]),np.zeros(2))
        self.assertIsNone(row["complete_mae_mm"])
        self.assertEqual((row["conditional_mae_mm"],row["capped_mm"]),(125.,562.5))

    def test_old_tail(self):
        row=s.single(np.array([.1,.3,np.nan]),np.zeros(3))
        self.assertAlmostEqual(row["conditional_p95_mm"],290.)
        self.assertAlmostEqual(row["p99_mm"],298.)
        self.assertNotIn("conditional_p95_mm",s.single(np.array([np.nan]),np.zeros(1)))

    def test_epsilon(self):
        p={k:dict(introduced_gt1m=0,new_gt1m=0) for k in ("main","tt")}
        x={k:dict(n=1,answered=1,gt1_answered=0,fine_hits=1,capped_mm=0.,
                  complete_mae_mm=0.) for k in a.PRIMARY}
        y={k:dict(v,complete_mae_mm=a.EPS) for k,v in x.items()}
        self.assertEqual(a.verdict(x,y,p)["failed"],["fine","edge_fine"])
        for k in ("fine","edge_fine"):
            y[k]["complete_mae_mm"]=1.
        v=a.verdict(x,y,p)
        self.assertTrue(v["passed"])
        self.assertFalse(a.drift_rule([v,v],dict(fine=1.,edge_fine=.9))["stable"])
        self.assertTrue(a.drift_rule([v,v],dict(fine=.5,edge_fine=.5))["stable"])
        p["main"]["introduced_gt1m"]=1
        self.assertFalse(a.verdict(x,y,p)["passed"])
        y["tt"]["complete_mae_mm"]=None
        self.assertIn("tt_raw",a.verdict(x,y,p)["failed"])

    def test_change_is_not_accuracy(self):
        ref=np.array([8.,8.])
        before=ref+.1
        after=ref+np.array([.05,-.05])
        self.assertTrue((abs(after-ref)<abs(before-ref)).all())
        self.assertGreater(abs(np.diff(after)[0]),abs(np.diff(before)[0]))
        x=s.pair(np.array([0.,np.nan]),np.array([np.nan,0.]),np.zeros(2))
        self.assertEqual((x["both"],x["added_gain_mm"],x["lost_gain_mm"]),(0,500.,-500.))
        self.assertIsNone(x["raw_shared_gain_mm"])

    def test_aggregate_table(self):
        r=s.row("score","test","480","main",s.single(np.array([np.nan]),np.zeros(1)))
        self.assertEqual(a.parse(a.table([r])),[r])
        with self.assertRaises(ValueError):
            a.summary([r,r],{})
        with self.assertRaises(ValueError):
            s.official(None,{},"volume_native")

    def test_isolated_field_fixture(self):
        json.dumps(s.c.prior.selftest(), allow_nan=False)


if __name__=="__main__":
    unittest.main(verbosity=2)
