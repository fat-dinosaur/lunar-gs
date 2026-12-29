"""E052 pre-run checks on analytic stereo and linear examples."""
import os,unittest
import numpy as np
from bounded import Limited,assemble,project
from check_plane import fixture
from plane import Matcher

class TestBound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod=Limited(os.environ['PLANE_LIB'])
        cls.plane=Matcher(os.environ['PLANE_LIB'])
    def test_original(self):
        photo,d,valid,q=fixture()
        q[5:14,15:33]=True
        d[:]=6.25
        a=self.mod.patch(photo,d,valid,q,'A')
        old=self.plane.fit(photo,d,valid,q,'P','C',budget=.8)
        np.testing.assert_allclose(a['t'],old['d']-d[q],atol=3e-11)
        np.testing.assert_allclose(a['loss'],old['after'],atol=3e-11)
        self.assertTrue(np.all(a['stable']))
    def test_controls(self):
        photo,d,valid,q=fixture()
        q[:]=True
        d[:]=8
        a={m:self.mod.patch(photo,d,valid,q,m) for m in 'ABCD'}
        a['small']=self.mod.patch(photo,d,valid,q,'B',2)
        for m,v in a.items():
            s=abs(v['s'])+abs(v['h'])
            self.assertLessEqual(abs(v['t']).max(),.80000001)
            self.assertLessEqual((abs(v['t'])+s).max(),1.4000001 if m not in 'AD' else .8000001)
            if m in ('B','small'):
                self.assertLessEqual(s.max(),.6000001)
        ans=assemble(d[q],100,a,52000)
        self.assertEqual(np.count_nonzero(ans['S']),np.count_nonzero(ans['R']))
        self.assertGreater(int(a['B']['edge'].sum()),20)
    def test_box(self):
        d=np.full(8,120.)
        fb=500.
        z=np.ones(8)
        t=np.array([-.4,-.3,-.2,-.1,.1,.2,.3,.4])
        b={'t':t,'q':.15*z,'stable':z,'edge':0*z,'loss':.3*z}
        a,l,h,ok=project(d,fb,b)
        x=fb/(d+a)
        for y in (l,h):
            self.assertTrue(np.all(abs(x-y)<=abs(fb/d-y)+1.e-12))
        np.testing.assert_array_equal(a[3:5],0.)
        self.assertTrue((abs(a[[2,5]])<.2).all())
        self.assertTrue(ok.all())
        self.assertTrue(np.all(project(d,fb,b,{**b,'t':-t})[0]==0))
        self.assertTrue(np.all(project(d,fb,{**b,'loss':.81*z})[0]==0))
        self.assertTrue(np.all(project(d,fb,{**b,'edge':z})[0]==0))

if __name__=='__main__':
    unittest.main()
