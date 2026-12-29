"""Independent finite-difference checks of the frozen one-step image response."""
import os,unittest
import numpy as np
from plane import Matcher
from surface54 import Fitter,bank,XY,ess,equalize

def test_case():
    rng=np.random.default_rng(29)
    left=rng.uniform(.18,.81,(19,35))
    right=np.roll(left,-8,axis=1)*1.02+.02+rng.normal(0,.007,left.shape)
    d=np.full_like(left,8.22)
    d[:,2:5]=np.nan
    ok=np.ones((2,*d.shape),'uint8')
    ok[1,3,4:6]=0
    return np.stack([left,right]),d,ok

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Fitter(os.environ['SURFACE_LIB'])

    def test_circular_matches_existing(self):
        photo,d,ok=test_case()
        m=Matcher(os.environ['PLANE_LIB'])
        q=np.isfinite(d)
        a=self.lib.fit(photo,d,ok,q)
        f=m.fit(photo,d,ok,q,'P','C',3,True,.8,10)
        # Same objective, including the interpolation and mask halo.
        np.testing.assert_allclose(a[:,0,0],f['d']-d[q],atol=3.e-9)
        np.testing.assert_allclose(a[:,0,1],3*f['sx'],atol=3.e-9)
        np.testing.assert_allclose(a[:,0,2],3*f['sy'],atol=3.e-9)
        np.testing.assert_array_equal(a[:,0,15],f['samples'])
        self.assertLess(abs(a[:,:,4]-a[:,:1,4]).max(),1.e-6)
        self.assertTrue(np.all(a[a[:,0,15]<49,:,5]==0))

    def test_ess_and_shape(self):
        w,p=bank()
        for i in range(5):
            self.assertAlmostEqual(ess(w[0]),ess(w[i]),10)
            eig=np.linalg.eigvalsh(p[i])
            self.assertAlmostEqual(np.sqrt(eig[1]/eig[0]),2.5 if i else 1.)
            np.testing.assert_allclose(w[i],np.exp(-.5*np.sum((XY@p[i])*XY,axis=1)),atol=1.e-14)

    def test_differential(self):
        photo,d,ok=test_case()
        q=np.zeros_like(d,bool)
        q[10,23]=True
        p=self.lib.fit(photo,d,ok,q)[0]
        x,y=XY.T.astype(int)
        a=np.column_stack([x*0+1,x/3.,y/3.])
        rows,cols=10+y,23+x
        indices=np.flatnonzero(ok)
        for out in p:
            self.assertEqual(out[14],0)
            self.assertEqual(out[15],49)
            sh=int(out[5])
            if sh<5:
                w=bank()[0][sh]
            else:
                L=photo[0,rows,cols]
                energy=(x*x+y*y)/(2*1.8**2)+(L-photo[0,10,23])**2/(2*max(1.e-4,L.var()))
                w=np.exp(-energy*equalize(energy,ess(bank()[0][0])))
            w=w/w.sum()
            def residual(img,t):
                u=cols-d[q][0]-a@t
                k=np.floor(u).astype(int)
                r=u-k
                M=np.array([[0,1,0,0],[-1,0,1,0],[2,-5,4,-1],[-1,3,-3,1]],float)
                M[1:]*=.5
                taps=(r[:,None]**np.arange(4))@M
                R=(img[1,rows[:,None],k[:,None]+np.arange(-1,3)]*taps).sum(axis=1)
                L=img[0,rows,cols]
                def std(z):
                    z=z-w@z
                    return z/np.sqrt(w@(z*z))
                return std(R)-std(L)
            delta=1.e-6
            t=out[:3]
            base=residual(photo,t)
            self.assertAlmostEqual(out[3],w@(base**2),9)
            J=np.stack([(residual(photo,t+e)-residual(photo,t-e))/(2*delta)
                        for e in np.eye(3)*delta],axis=1)
            H=J.T@(w[:,None]*J)
            self.assertAlmostEqual(H[0,0],out[19],6)
            operator=np.linalg.solve(H+(1.e-12+1e-8*np.trace(H))*np.eye(3),J.T*w)
            # Move pixels in the two RAW arrays, not already-interpolated rays.
            V=np.zeros((3,3))
            for i in indices:
                l=photo.copy()
                l.flat[i]+=delta
                r=photo.copy()
                r.flat[i]-=delta
                vec=operator@(residual(l,t)-residual(r,t))/(2*delta)
                V+=out[18]*np.outer(vec,vec)
            np.testing.assert_allclose(V[np.triu_indices(3)],out[8:14],atol=3e-10,rtol=2e-6)
            self.assertAlmostEqual(np.linalg.solve(V[1:,1:]+1.e-8*np.eye(2),t[1:])@t[1:],out[17],3)

    def test_uniform_invalid(self):
        p,d,v=test_case()
        o=self.lib.fit(np.ones_like(p),d,v,np.isfinite(d))
        self.assertTrue((o[:,:,14]>0).all())
        self.assertTrue((o[:,:,:3]==0).all())

if __name__=='__main__':
    unittest.main()
