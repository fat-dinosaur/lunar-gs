"""人工故障与边界，不打开本批预测或计分材料。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import score393 as s
import check393 as c
import ballot as b
from domain393 import bands,impact
from score393 import ar


def local(u,v,truth,first,second,scope="fine"):
    a,x,r=[np.array(z,float) for z in (u,v,truth)]
    point=scope=="fine"
    ix=(np.arange(len(a)),) if point else (np.array([0]),np.array([len(a)-1]))
    view=lambda z:dict(z=z,alpha=np.isfinite(z).astype(float))
    val=lambda z:s.old.sample(z,ix)
    return s.reach(a,x,r,ix,val(a),val(x),val(r),None,None,view(a),view(x),
                   np.array(first,bool),np.array(second,bool),scope)


class Cases(unittest.TestCase):
    def test_kernel_evidence(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        cam=dict(fx=10.,fy=10.,base=.2,cx=4.,cy=4.)
        state=dict(xyz=np.array([[0.,0.,2.]]),scale=np.full((1,3),.04),
                   quat=np.array([[1.,0.,0.,0.]]),id=np.array([7]))
        w=dict(direct=np.ones((1,2)),share=np.ones((1,2)),train=np.ones((1,2)),
               near=np.array([False]))
        def get(p,*k):
            return state if p.name=="state.npz" else w
        def doc(p):
            return dict(config=dict(camera=cam),retint=[dict(explains=True)])
        pix=4*b.W+4
        panel=SimpleNamespace(z=np.zeros(b.SIZE))
        with patch.object(s.m,"N",0),patch.object(s.m,"read",get),patch.object(s.m,"load",doc), \
             patch.object(s.old,"support",lambda p:{"main":(np.array([pix]),)}):
            masks={a:np.ones(b.SIZE,bool) for a in ar.INITIAL}
            rows=list(s.kernel_evidence(Path("."),Path("."),masks,{"pooled":panel}))
        self.assertEqual(b.SIZE,493185)
        self.assertTrue(len(rows)==8 and all(row["hits"]==row["touch"]==row["retint"]==1 for row in rows))

    def test_boundary(self):
        z,d,zz,d2=c.roundtrip(625.3173359402946,48.)
        self.assertTrue(d2<d<48)
        self.assertNotEqual(float(np.float32(625.3173359402946)/np.float32(48.)),z)
        self.assertGreater(zz,z)
        self.assertFalse(c.outside(np.array([48,-1.5,-11,-2])).any())
        self.assertTrue(c.outside(np.array([d,-1.5,-11,-2])).any())

    def test_zero_contact(self):
        roi=bands()["pooled"]
        self.assertEqual(c.n(roi),99200)
        a=dict(z=np.ones_like(roi,float),alpha=np.ones_like(roi,float))
        x=dict(z=a["z"].copy(),alpha=a["alpha"])
        x["z"][~roi]=2
        diff=impact(a,x)
        self.assertTrue(diff["large"].any())
        self.assertFalse(diff["changed"][roi].any())

    def test_crossing(self):
        r=local([1.,2.],[3.,2.],[2.,2.],[1,0],[1,0])
        self.assertEqual((r["changed"],r["tie"],r["diff_ab"]),(1,1,1))
        r=local([1.],[2.],[2.],[0],[0])
        self.assertIsNone(r["mae_a"])
        self.assertEqual((r["union"],r["other_gain_mm"]),(0,-1000.))

    def test_direction(self):
        r=local([2.1,2,2,2,1.9],[2.2,2,2,2,2.2],[2]*5,
                [0]*5,[1,0,0,0,0],"edge_fine")
        self.assertEqual((r["only_b"],r["edge_reversal"],r["both_better_harm"]),(1,1,1))
        self.assertAlmostEqual(r["part_gain_mm"],-200.)

    def test_subset_and_nonresponse(self):
        r=local([2,2.5,4,np.nan,2.],[2.1,2,np.nan,2.,3.],[2]*5,[1,0,1,0,0],[0,0,0,1,1])
        self.assertEqual((r["new"],r["lost"],r["common"],r["add"]),(1,1,2,1))
        self.assertIsNone(r["mae_a"])
        self.assertGreater(r["part_gain_mm"],0.)
        self.assertLess(r["part_gain_mm"]+r["other_gain_mm"],0.)

    def test_guard_veto(self):
        z=dict(alpha=.1,gain=1.,far=.95,isolated="pass")
        self.assertEqual(b.first_pass(z,True),"rival")
        self.assertEqual(b.first_pass(z,False),"pass")
        z["far"]=np.nextafter(.95,0.)
        self.assertEqual(b.first_pass(z,True),"pass")
        z["alpha"]=np.nextafter(.1,0.)
        self.assertEqual(b.first_pass(z,True),"thin")

    def test_zero_trigger_and_alias(self):
        same={j:"keep" for j in c.ARMS}
        self.assertEqual(c.schedule(same,0)[1],[])
        same["guard"]="guard"
        route,draws=c.schedule(same,1)
        self.assertEqual(route["ncc"],"keepA")
        self.assertTrue(all(sorted(d)==["guard","keepA","keepB"] for d in draws))

    def test_wave(self):
        limit=.09
        self.assertFalse(ar.delta_test([.25,limit+ar.EPS],limit)[1])
        self.assertTrue(ar.delta_test([np.nextafter(limit+ar.EPS,1.)],limit)[1])
        def metric(i,a,k):
            return limit if i==7 and a=="keepB" else 0.
        def compare(i,a,d):
            v=.02 if d=="ncc" and i==4 else .2
            return dict(passed=i!=2,gains_mm=dict(fine=.2,edge_fine=v))
        result=ar.repeat(compare,metric)
        self.assertEqual(result["required"]["accepted_blocks"],[0,1,3,5,6,7])
        self.assertFalse(result["required"]["passed"])

    def test_different_flat(self):
        self.assertIn(("score","zero","pooled","relief","all"),ar.keyset())
        self.assertIn(("score","flat","pooled","tt","all"),ar.keyset())
        self.assertEqual(len(ar.IMPACTS),71)
        self.assertEqual(s.predecessor("b7_ncc_raw"),"ncc_raw")

    def test_new_gt1m(self):
        ref=np.full(4,2.)
        a,b0=np.array([4.,2,3,4]),np.array([3.,4,2,np.nan])
        r=s.old.pair(a,b0,ref)
        self.assertEqual((r["introduced_gt1m"],r["fixed_gt1m"],r["new_gt1m"]),(1,1,1))


if __name__=="__main__":
    unittest.main()
