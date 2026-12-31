"""R385 人工反例。默认不读任何正式输入。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import execution as ex
import material as mat
import projection
import score385 as s

ar = s.ar


class Synthetic(unittest.TestCase):
    def test_global_local_and_stable_differ(self):
        components = mat.weak([[], [0], [1], [2], []])
        def measure(active):
            vis = np.ones((5,2))
            if active[:3].any():
                vis[np.flatnonzero(active)[0], 1] = .4999
            return vis
        res, _, cascade, hist = mat.rollback(np.arange(5), np.ones(5,bool),components,measure)
        self.assertEqual([int(res[k].sum()) for k in ("legacy","local3","stable")],[0,1,2])
        self.assertEqual((len(hist),cascade.sum()),(4,2))

    def test_both_eyes_at_gate(self):
        status = mat.losses(np.ones((3,2)), np.array([[.5,.5],[.5,.49],[.3,.4]]),
                            np.array([True,True,False]))
        self.assertEqual((status["moved_bad"],status["lost"],status["lost_all"],status["lost_lr"]),
                         (1,1,2,1))

    def test_rays(self):
        cam = dict(fx=20.,fy=20.,cx=0.,cy=0.,base=.2)
        def state(z):
            return dict(xyz=np.array([[0.,0.,z]]), scale=np.array([[z,z,z*z]])*.01,
                        quat=np.array([[1.,0.,0.,0.]]))
        a, b = state(2.), state(1.)
        same = projection.difference(cam,a,b,np.array([2.]))
        self.assertLess(max(v["relative"] for v in same.values()),1e-12)
        self.assertGreater(projection.difference(cam,a,b,np.array([-2.]))["R"]["px"],1.)
        b["scale"][:,2] *= 2.
        self.assertGreater(projection.difference(cam,a,b,np.array([2.]))["R"]["relative"],.1)

    def test_equivalence(self):
        classes = {k:k for k in ar.INITIAL}
        classes.update(plane_joint="keep", thin_joint="plane_stable")
        plan, orders = ex.plan(classes,2)
        self.assertEqual(len(orders),8)
        self.assertEqual(plan["thin_joint"],"plane_stable")
        self.assertEqual(plan["plane_joint"],"keepA")
        for o in orders:
            self.assertEqual(set(o),{"keepA","keepB","plane_stable","thin_stable"})
        self.assertEqual(ex.plan(classes,0),({},[]))

    def test_endpoints(self):
        ref = np.array([2.,2.])
        old, new = ref+.2, ref+[.1,-.1]
        v = s.reversals(new,old,ref,np.diff(new),np.diff(old),np.diff(ref),
                        (np.array([0]),np.array([1])))
        self.assertEqual(v["both_better_harm"],1)
        new[0] = np.nan
        self.assertEqual(s.reversals(new,old,ref,np.diff(new),np.diff(old),np.diff(ref),
                            (np.array([0]),np.array([1])))["edge_reversal"],0)

    def test_severe_and_missing(self):
        a = np.array([1.2,np.nan,.9,1.1,1.,np.nan])
        b = np.array([.9,1.2,1.2,np.nan,1.,np.nan])
        r = s.old.pair(a,b,np.zeros_like(a))
        self.assertEqual([r[k] for k in ("both","added","lost","neither","introduced_gt1m",
                                         "new_gt1m","lost_gt1m","fixed_gt1m")],[3,1,1,1,1,1,1,1])
        self.assertIsNone(s.old.single(a,np.zeros_like(a))["complete_mae_mm"])

    def test_strict_line(self):
        edge = .03+ar.EPS
        self.assertFalse(ar.delta_test([1.,edge],.03)[1])
        self.assertTrue(ar.delta_test([1.,np.nextafter(edge,1.)],.03)[1])
        self.assertFalse(ar.delta_test([1.,None],.03)[1])

    def test_largest_and_best(self):
        def compute(noise, bad):
            def metric(i,a,k):
                return 0. if a=="keepA" else (noise if i==7 else 0.)
            def check(i,a,b):
                delta = .02 if i==1 and b=="keepB" else .5
                return dict(passed=i!=bad,gains_mm=dict(fine=delta,edge_fine=delta))
            return ar.repeat(check,metric)
        x = compute(.1,-1)
        self.assertFalse(x["vs_keeps"]["plane_joint"]["passed"])
        self.assertTrue(x["vs_stable"]["plane"]["passed"])
        self.assertFalse(compute(.01,7)["vs_stable"]["plane"]["passed"])
        self.assertTrue(compute(.01,-1)["vs_keeps"]["plane_joint"]["passed"])

    def test_new_error_even_if_count_balanced(self):
        a = {k:dict(n=5,answered=5,gt1_answered=1,capped_mm=1.,fine_hits=4,complete_mae_mm=1.)
             for k in ar.PRIMARY}
        b = {k:dict(v,complete_mae_mm=2.) for k,v in a.items()}
        p = {k:dict(introduced_gt1m=0,new_gt1m=0) for k in ar.PRIMARY}
        self.assertTrue(ar.verdict(a,b,p)["passed"])
        p["tt"]["introduced_gt1m"] = 1
        self.assertEqual(ar.verdict(a,b,p)["failed"],["tt_new"])
        a["fine"].pop("complete_mae_mm")
        self.assertIn("fine",ar.verdict(a,b,p)["failed"])


if __name__=="__main__":
    unittest.main()
