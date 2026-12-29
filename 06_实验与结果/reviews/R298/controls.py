"""R298. Analytic checks and an independent Gaussian linear-model positive control."""
from pathlib import Path
import sys
if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from cases import CASES, GAIN, TERMS, render
from local_info import local_fit
from estimators import KERNEL, GRID, D1, OFFSETS, estimate


def need(ok,message):
    if not ok:
        raise AssertionError(message)


def close(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def zncc(a,b):
    x,y = a-a.mean(), b-b.mean()
    return (x@y)/np.sqrt((x@x)*(y@y))


def hand():
    close(KERNEL@OFFSETS**5,(-GRID)**5)
    close(D1@OFFSETS,1.)
    x = np.arange(-2.,3.)
    left = np.stack([x+4]*2)[:,None,:]
    need(not local_fit(left,left,np.ones_like(left),0.,1.)["valid"],"ramp")
    need(not any(r["valid"] for r in estimate(np.ones((2,2,5,11)),1.).values()),"flat")
    t = np.arange(12.)
    pattern = 2.+np.cos(5*np.pi*t/6)
    wrong = 2.+np.cos(5*np.pi*(t+1.2)/6)
    close(zncc(pattern,wrong),-1.)
    c = np.array([1.,-1.])[:,None]
    a = np.array([2.,1.])[:,None]
    f = (x-c)**2
    g = a*2*(x-c)
    r = a*f+3.
    def test(l=f,rr=r,grad=g,**kw):
        return local_fit(l[:,None,:],rr[:,None,:],grad[:,None,:],0.,1.,**kw)
    single = test()
    close(single["lamp_info"],[1120/27,280/27])
    both = test(plane=True)
    close(both["info_px2_inv"],896/27)
    need(not test(plane=True,free="second")["valid"],"slope plus relative offset")
    need(not test(f[[0,0]],r[[0,0]],g[[0,0]],plane=True)["valid"],"same center")
    need(not test(free="common")["valid"],"common drift")
    need(not test(rr=-r)["valid"],"negative gain")
    full = np.zeros((10,6))
    for j in (0,1):
        k = slice(j*5,j*5+5)
        full[k,:2] = np.column_stack((g[j],x*g[j]))
        full[k,2+2*j:4+2*j] = np.column_stack((f[j],np.ones(5)))
    close(1/np.linalg.inv(full.T@full)[0,0],896/27)

    def loss(d,s):
        shifted = a*((1+s)*x+d-c)**2+3.
        return sum(((r[j]-r[j].mean())**2).sum()*(1-zncc(f[j],shifted[j])**2) for j in (0,1))

    h = .0001
    p = (loss(h,0)+loss(-h,0)-2*loss(0,0))/(2*h*h)
    q = (loss(0,h)+loss(0,-h)-2*loss(0,0))/(2*h*h)
    b = (loss(h,h)-loss(h,-h)-loss(-h,h)+loss(-h,-h))/(8*h*h)
    hessian = p-b*b/q
    close(hessian,896/27,1e-6)
    # Two distinct eye PSFs, positive gains and depths produce identical means.
    def seen(d,v,alpha):
        k = np.array([1.,2.])
        box = 2*np.sinh(k/2)/k
        coef = np.array([[.004,.002],[.006,.001]])
        return (coef*box*alpha*np.exp(k*d+k*k*v/2))@np.exp(k[:,None]*x)+.07
    diff = abs(seen(.12,.25,1.)-seen(0.,.33,np.exp(.08))).max()
    need(diff<1e-12,"PSF ambiguity")
    # Half-phase calibration conflict with two explicit gains.
    theta = np.arctan(3/5)/np.pi
    def grad(z):
        return np.sin(np.pi*(z+.25))+4*np.sin(np.pi*(z-.25))
    close(grad(theta),0.)
    return dict(two_lamps_info=both["info_px2_inv"],zncc_hessian_info=hessian,
                psf_pair_max_abs=float(diff),wrong_units_px=float(theta),
                two_lamps_shift_only=single["lamp_info"])


def positive_control():
    # True derivative of the integrated signal at zero warp. No derivative of noise.
    x,y = np.meshgrid(np.arange(-5.,6.),np.arange(-4.,5.))
    n = x.size
    clean = [render(CASES[0],j,0,0.,x,y)[0] for j in range(2)]
    targets = [render(CASES[0],j,1,0.,x,y)[0] for j in range(2)]
    g = np.zeros((2,*x.shape))
    for j in range(2):
        for a,k,l,phase in TERMS[j]:
            mtf = np.exp(-2*np.pi**2*.55**2*(k*k+l*l))*np.sinc(k)*np.sinc(l)
            g[j] -= GAIN[j]*2*np.pi*k*a*mtf*np.sin(2*np.pi*(k*x+l*y)+phase)
    sigma = .004
    q = local_fit(clean,targets,g,sigma,sigma,plane=True)
    close(q["d_px"],0.)
    # Full whitened raw-data Jacobian. Nuisance includes every left latent intensity.
    design = np.zeros((2*n,7))
    design[:,:3] = g.reshape(-1,1)*np.tile(
        np.column_stack((np.ones(n),x.ravel(),y.ravel())),(2,1))
    for j in (0,1):
        design[j*n:(j+1)*n,3+2*j:5+2*j] = np.column_stack((clean[j].ravel(),np.ones(n)))
    raw = np.zeros((4*n,2*n+7))
    raw[:2*n,7:] = np.eye(2*n)
    raw[2*n:,7:] = np.diag(np.repeat(GAIN,n))
    raw[2*n:,:7] = design
    cov = np.linalg.inv(raw.T@raw)*sigma**2
    close(q["sd_px"]**2,cov[0,0],1e-11)
    estimator = np.linalg.solve(raw.T@raw,raw.T)[0]
    close(estimator@raw,np.eye(1,len(estimator@raw))[0])
    rng = np.random.default_rng(29802)
    error = rng.normal(0.,sigma,(4096,len(estimator)))@estimator
    ratio = error.std(ddof=1)/q["sd_px"]
    coverage = np.mean(abs(error)<=1.96*q["sd_px"])
    return dict(n=len(error),bias_px=float(error.mean()),theory_sd_px=q["sd_px"],
                empirical_sd_px=float(error.std(ddof=1)),ratio=float(ratio),
                coverage=float(coverage))


if __name__=="__main__":
    print(hand())
    print(positive_control())
