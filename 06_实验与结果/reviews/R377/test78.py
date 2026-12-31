"""独立原始逐层渲染和凸求解复核。仅人工数组，不跑正式 28 例。"""
import unittest
import numpy as np
from artificial import CAM, make, render
from independent import naive, oracle
import propose78 as app


class Check(unittest.TestCase):
    def test_profile(self):
        self.assertEqual(oracle.tests(),29)
        rng = np.random.default_rng(78)
        y = rng.normal(size=(128,17))
        x = rng.random(y.shape)
        B = rng.random(y.shape)
        B[::3] = .25
        x[0] = 0
        x[1] *= 1.e-170
        cap = np.where(np.arange(len(y))%2,.15,.95)
        a,b,err = app.triangle(y,x,B,cap)
        self.assertTrue(np.all((b>=0)&(a>=b)&(a<=cap+1e-14)))
        bound = app.separator(y,x,B,cap)
        for i in range(len(y)):
            _,_,ref = oracle.solve(y[i],x[i],B[i],cap[i])
            self.assertAlmostEqual(err[i],ref,places=11)
            if bound[i]>1.e-10:
                self.assertGreater(ref,.01**2)
        v = np.full_like(x,.4)
        # 容差内存在一组解时，不得签相反结论。
        z = x*(.6*cap[:,None] - cap[:,None]*v)+rng.uniform(-.01,.01,x.shape)
        self.assertLessEqual(app.separator(z,x,v,cap).max(),1.e-10)
        print('maximum SSE gap',max(abs(err[i]-oracle.solve(y[i],x[i],B[i],cap[i])[2])
                                    for i in range(len(y))))

    def test_order(self):
        naive._self_test()
        rows = [(94,16,d,2.25,a,c) for d,a,c in [(56,.7,.4),(63,.6,.9),(73,.8,.5)]]
        src = make(rows)
        bg = .2+np.arange(CAM.width)/500.
        frozen = app.layers(CAM,src,bg)
        maximum = 0.
        for d in (50,56,60,63,68,73,80):
            new = make(rows+[(94,16,d,2.25,.55,.18)])
            j = frozen.order(new['xyz'][-1,2],3)
            g = app._stamp(CAM,*app.project(CAM,new))[-1]
            a,c = float(new['alpha'][-1]),float(new['gray'][-1])
            y = frozen.insert(j,g,a,a*c)
            maximum = max(maximum,float(abs(y-render(CAM,new,bg)).max()))
        self.assertLess(maximum,1.e-9)
        print('analytic/direct maximum',maximum)

    def test_equivalence(self):
        rows = [(94,16,58,2,.6,.82)]
        p,q = make(rows,dtype='f8'),make(rows,eta=.30,dtype='f8')
        lhs = app.field.covariance(p['quat'],p['scale'])
        rhs = app.field.covariance(q['quat'],q['scale'])
        self.assertGreater(np.linalg.norm(lhs-rhs)/np.linalg.norm(lhs),.1)
        np.testing.assert_allclose(render(CAM,p,.2),render(CAM,q,.2),atol=1.e-12,rtol=0)

    def test_separation(self):
        # 两个实体在固定层序下，屏幕阈值可使光度不再对 a 呈仿射。
        rows = [(96,16,56,2,.8,.25),(96,16,65,2,.45,.9)]
        im = render(CAM,make(rows),.2)
        actual = render(CAM,make(rows),.2,threshold=1/255,stop=1.e-4)
        self.assertGreater(abs(actual-im).max(),1.e-8)
        p = app.propose(CAM,im,make(rows[:1]))
        altered = im.copy()
        altered[:,1::2] = .3
        q = app.propose(CAM,altered,make(rows[:1]))
        self.assertEqual(p.anchor,q.anchor)
        np.testing.assert_array_equal(p.corr,q.corr)
        x,y = [app.decide(app.screen(p),f) for f in (im,altered)]
        self.assertEqual((x.index,x.a,x.gray),(y.index,y.a,y.gray))
        self.assertNotEqual(y.reason,'accept')


if __name__=='__main__':
    unittest.main(verbosity=2)
