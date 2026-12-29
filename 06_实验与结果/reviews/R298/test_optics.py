"""R298. Extra analytic checks after the main run. No input file or refitting."""
import unittest
import numpy as np


def transfer(k,v):
    return np.sinc(k/(2*np.pi))*np.exp(-.5*v*k**2)


class ProofChecks(unittest.TestCase):
    def test_bounded_ambiguity(self):
        k = np.array([np.pi/2,-3*np.pi/2])
        v = .25
        d = .12
        h = transfer(k,v)*np.exp(1j*k*d)
        h0 = transfer(k,v+.08)
        c = (h0[0]-h[0])/(h[1]-h0[1])
        coef = np.array([1.,c])/(1+abs(c))
        j = np.arange(-8,9)
        for lamp in (.32,.21j):
            def samples(filter_coeff):
                return np.real((lamp*coef*filter_coeff)@np.exp(1j*np.outer(k,j)))
            y = .5+samples(h)
            # Left-eye signal and gain are unchanged. All x have radiance in [.18,.82].
            np.testing.assert_allclose(y,.5+samples(h0),rtol=0,atol=1e-14)
            grad = samples(h*1j*k)
            design = np.column_stack((np.ones(len(j)),y))
            self.assertEqual(np.linalg.matrix_rank(np.column_stack((design,grad))),3)
            # For one common unknown Gaussian variance, both derivative fields
            # live in the same two-dimensional carrier space for this alias.
            self.assertEqual(np.linalg.matrix_rank(np.column_stack(
                (design,grad,samples(h*(-.5*k*k))))),3)

    def test_known_blur(self):
        # A complete period. Profile out two latent quadrature amplitudes,
        # one gain and two offsets in original data space.
        x = np.arange(12)
        omega = 2*np.pi*2/len(x)
        a, b, scale = 1.3,.17,.14
        vl, vr, sl, sr = .25,.89,.003,.009
        hl,hr = transfer(omega,vl),transfer(omega,vr)
        B = np.column_stack((np.cos(omega*x),np.sin(omega*x)))
        mat = np.zeros((2*len(x),6))
        mat[:len(x),1:3] = hl*B/sl
        mat[:len(x),4] = 1/sl
        mat[len(x):,0] = -a*hr*scale*omega*B[:,1]/sr
        mat[len(x):,1:3] = a*hr*B/sr
        mat[len(x):,3] = (hr*scale*B[:,0]+b)/sr
        mat[len(x):,5] = 1/sr
        expected = len(x)/2*(scale*omega*a*hr*hl)**2/(sr**2*hl**2+sl**2*(a*hr)**2)
        np.testing.assert_allclose(1/np.linalg.inv(mat.T@mat)[0,0],expected,rtol=1e-12)

    def test_sampling_and_units(self):
        k = np.array([1,3,5])*np.pi/6
        x = np.arange(12)
        signal = np.cos(k[:,None]*x)
        central = (np.roll(signal,-1,axis=1)-np.roll(signal,1,axis=1))/2
        true = -k[:,None]*np.sin(k[:,None]*x)
        norm = lambda v:np.sum(v*v,axis=1)
        np.testing.assert_allclose(norm(central)/norm(central)[0],[1,4,1])
        np.testing.assert_allclose(norm(true)/norm(true)[0],[1,9,25])
        grid = np.linspace(-.75,.75,15001)
        losses = np.sin(np.pi/2*(grid[:,None]-[-.25,.25]))**2
        for cost in (losses.mean(1),losses.max(1)):
            self.assertAlmostEqual(grid[cost.argmin()],0.)
        self.assertAlmostEqual(grid[(losses @ [1,4]).argmin()],np.arctan(.6)/np.pi,places=4)


if __name__=="__main__":
    unittest.main()
