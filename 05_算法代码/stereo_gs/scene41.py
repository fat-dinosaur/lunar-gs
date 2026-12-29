"""E041. A calibrated pinhole stereo simulator independent of Gaussian rendering."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter

@dataclass(frozen=True)
class Pair:
    width: int = 128
    height: int = 96
    fx: float = 96.
    fy: float = 96.
    cx: float = 63.5
    cy: float = 47.5
    base: float = 10.

    def grid(self):
        v, u = np.mgrid[:self.height, :self.width]
        return u.astype(float), v.astype(float)

    def xyz(self, u, v, z):
        return np.stack(((u-self.cx)*z/self.fx, (v-self.cy)*z/self.fy, z), -1)

K = Pair()
ARMS = [(0., -.6), (0., 0.), (0., .6), (0., 1.2),
        (1.2, 0.), (1.2, .6), (1.2, 1.2), (1.2, 1.8)]

def r2(u, v):
    return ((u-79.5)**2 + (v-47.5)**2) / 256.

def surface(u, v, a):
    return 30. + a * np.maximum(1.-r2(u, v), 0.)**2

def masks():
    u, v = K.grid()
    rr = r2(u, v)
    return dict(core=rr<=.25**2, rim=(rr>=1.1**2)&(rr<=1.35**2), local=rr<=1.35**2,
                grid=(u>=40)&(u<120)&(v>=8)&(v<88))

def on_left(u_right, v, a):
    # max |dz/du| <= 8*|a|/(3*sqrt(3)*16); for |a|<=1.8 and z>=28.2,
    # the fixed point map has derivative < .21. No hidden second root.
    if not -.6 <= a <= 1.8:
        raise ValueError(a)
    u = u_right + 32.
    for _ in range(20):
        u = u_right + K.fx*K.base / surface(u, v, a)
    if np.max(abs(u-u_right-K.fx*K.base/surface(u,v,a)))>1e-10:
        raise ArithmeticError("right to left inversion")
    return u

def radiance(seed, u, v):
    # Smooth, left-ray indexed Lambertian outgoing intensity, no change of light.
    g = np.random.default_rng(seed)
    theta, phi = g.uniform(0,2*np.pi,(2,16))
    freq = 2*np.pi / g.uniform(3.5,15.,16)
    x = np.zeros_like(u)
    for t, p, f in zip(theta, phi, freq):
        x += np.cos((np.cos(t)*u+np.sin(t)*v)*f+p)
    return .45+.36*np.tanh(x/4.)

def stereo(seed, a, noise=.003, k=3):
    if a not in (0.,1.2):
        raise ValueError(a)
    f = np.arange(k)/k - (k-1)/(2*k)
    u,v = np.meshgrid((np.arange(K.width)[:,None]+f).ravel(),
                      (np.arange(K.height)[:,None]+f).ravel())
    rng = np.random.default_rng([seed, 411])
    images=[]
    for left_u in (u, on_left(u,v,a)):
        raw = radiance(seed,left_u,v)
        avg = raw.reshape(K.height,k,K.width,k).mean((1,3))
        images.append(np.clip(gaussian_filter(avg,.45)+rng.normal(0.,noise,avg.shape),0.,1.))
    return np.asarray(images,np.float32)

def starting(z):
    u,v = K.grid()
    return K.xyz(u, v, z).astype(np.float32)

def train_targets():
    u,v = K.grid()
    m = (v>=5)&(v<91)
    return np.stack([m&(u>=37)&(u<123),m&(u>=5)&(u<91)])

def self_test():
    u,v=K.grid()
    for a in (-.6,0.,.6,1.2,1.8):
        z=surface(u,v,a)
        np.testing.assert_allclose(on_left(u-960/z,v,a),u,atol=1e-10)
        x,y,_=starting(z).transpose(2,0,1)
        np.testing.assert_allclose(K.cx+x*K.fx/z,u,atol=1e-5)
        np.testing.assert_allclose(K.cy+y*K.fy/z,v,atol=1e-5)
    flat,pit=stereo(41000,0),stereo(41000,1.2)
    assert np.array_equal(flat[0],pit[0])
    assert not np.array_equal(flat[1],pit[1])
    assert train_targets().sum((1,2)).tolist()==[86*86]*2
    print("scene41 OK", {k:int(v.sum()) for k,v in masks().items()})

if __name__=="__main__":
    self_test()
