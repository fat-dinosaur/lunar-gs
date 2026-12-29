import unittest
import numpy as np
from terrain_splat.surfel import lift,intersect

K=dict(fx=213.,fy=240.,cx=13.7,cy=22.1,baseline=.23)

class Surfel(unittest.TestCase):
    def test_direct_perspective_and_density(self):
        rng=np.random.default_rng(54)
        count=130
        uv=rng.uniform(-55,55,(count,2))
        d=rng.uniform(2.,41.,count)
        slope=rng.uniform(-.27,.27,(count,2))
        A=rng.normal(size=(count,2,2))
        P=A@A.transpose(0,2,1)+.1*np.eye(2)
        off=rng.uniform(-2.,2.,(count,2))
        field=lift(uv,d,slope,P,**K)
        q,g=intersect(off,d,slope,P)
        eigen=np.linalg.eigvalsh(field.covariance)
        self.assertTrue(np.all(eigen[:,1]>0))
        np.testing.assert_allclose(eigen[:,0],0,atol=1.e-11)
        for i in range(count):
            u,v=uv[i]+off[i]
            ray=np.array([(u-K['cx'])/K['fx'],(v-K['cy'])/K['fy'],1.])
            x,n=field.xyz[i],field.normal[i]
            self.assertGreater(n@x,0.)
            xyz=ray*((n@x)/(n@ray))
            self.assertAlmostEqual(q[i],K['fx']*K['baseline']/xyz[2],10)
            r=xyz-x
            C=field.covariance[i]
            check=np.exp(-.5*r@np.linalg.pinv(C,hermitian=True)@r)
            self.assertAlmostEqual(g[i],check,10)
            j=K['fx']/x[2]
            k=K['fy']/x[2]
            J=np.array([[j,0,-j*x[0]/x[2]],[0,k,-k*x[1]/x[2]]])
            np.testing.assert_allclose(J@C@J.T,np.linalg.inv(P[i]),rtol=1e-9,atol=1e-10)
    def test_flat_broadcast(self):
        uv=np.array([[0,0],[3,2]])
        a=lift(uv,6,[0,0],np.eye(2),**K)
        np.testing.assert_allclose(a.normal,[[0,0,1],[0,0,1]])
        d,w=intersect(uv,6,[0,0],np.eye(2))
        np.testing.assert_allclose(w,[1.,np.exp(-6.5)])
        np.testing.assert_allclose(d,6.)
    def test_invalid(self):
        for p in ([[1,1],[1,1]],[[1,2],[1,4]],[[-1,0],[0,-2]]):
            with self.assertRaises(ValueError):
                lift([0,0],4,[0,0],p,**K)
        with self.assertRaises(ValueError):
            intersect([3,4],5,[-3,0],np.eye(2))
        with self.assertRaises(ValueError):
            lift([0,0],4,[0,0],np.eye(2),**dict(K,baseline=0))
