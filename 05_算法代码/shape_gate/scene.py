"""E030 A-only forward process. No estimator import. All fields measured in SI."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from pit_forward.model import Shape, Truth, profile, _cosines, require
from pit_forward.geometry import View, _frames, _beam, _hit, _rotation, N


LAWS=("lambert","ls","power","mixture")
WORLDS=("F","M","D05","D10","D20","D50","P")
SHALLOW=dict(D05=.05,D10=.10,D20=.20,D50=.50)


def stream(seed, purpose, pilot):
    require(type(seed) is int and 0<=seed<2**128 and type(pilot) is bool,"seed domain")
    words=[(seed>>(32*i))&0xffffffff for i in range(4)]
    return np.random.Generator(np.random.PCG64([30,int(pilot),*words,purpose]))


def parameters(seed,pilot):
    w,x,y=stream(seed,0,pilot).uniform([4.,-1.,-1.],[7.,1.,1.])
    depth=stream(seed,1,pilot).uniform(.8,2.4)
    gain=np.exp(stream(seed,2,pilot).uniform(np.log(.8),np.log(1.25)))
    mix=stream(seed,3,pilot).uniform(.15,.85)
    return Shape(float(w),float(x),float(y)),float(depth),float(gain),float(mix)


def waves(seed,pilot):
    rnd=stream(seed,4,pilot)
    k=2*np.pi/(3.*8.**((np.arange(24)+rnd.random(24))/24.))
    a=rnd.uniform(0.,2*np.pi,24)
    return np.column_stack((k*np.cos(a),k*np.sin(a),rnd.uniform(0.,2*np.pi,24)))


def texture(spectrum,x,y):
    rho=np.zeros_like(x)
    for u,v,t in spectrum:
        rho+=np.sin(u*x+v*y+t)
    return .4*(1.+(.2/24.)*rho)


def light(zx,zy,sun,view,law,k):
    i,e=_cosines(zx,zy,sun,view)
    require(np.all(i>0.) and np.all(e>0.),"unlit")
    if law=="lambert":
        return i
    if law=="ls":
        return i/(i+e)
    if law=="power":
        return i/(i+e)**k
    require(law=="mixture","law")
    return i*((1-k)+k/(i+e))


@dataclass(frozen=True)
class Optics:
    projectors:tuple
    suns:tuple
    views:np.ndarray
    cameras:tuple


def optics():
    """Camera and illumination constants only. Images and shape parameters absent."""
    views=tuple(View(f.camera.pid,f.sample0,f.line0,f.sun,f.view,0.,f.camera,None)
                for f in _frames("A"))
    suns=tuple(np.stack((views[0].sun,_rotation(t)@views[1].sun)) for t in (0.,85.))
    observers=np.stack([f.view for f in views])
    for array in (*suns,observers):
        array.flags.writeable=False
    return Optics(tuple(f.local for f in views),suns,observers,tuple(f.camera for f in views))


def truth_depth(world,deep):
    if world in ("F","M"):
        return 0.
    if world=="P":
        return deep
    return SHALLOW[world]


def sample_digest(images):
    return sha256(np.ascontiguousarray(images,dtype="<f8").tobytes()).hexdigest()


def generate(seed,*,pilot,flat_only,opt):
    """Each record pairs a full observation with truth for a separate sidecar."""
    shape,deep,gain,k=parameters(seed,pilot)
    spec=waves(seed,pilot)
    noise=np.stack([.002*stream(seed,5+j,pilot).standard_normal((N,N)) for j in range(2)])
    scenes=[]
    for world in (WORLDS[:2] if flat_only else WORLDS):
        depth=truth_depth(world,deep)
        frame=[]
        for j in range(2):
            p=_hit(_beam("A",j,3),0.,Truth(depth,shape))
            tex=texture(spec,p.x,p.y)
            sx=sy=None
            if world=="M":
                _,sx,sy=profile(p.x,p.y,deep,shape)
            frame.append((p,tex,sx,sy))
        for law in LAWS:
            clean=[]
            for j,(p,rho,sx,sy) in enumerate(frame):
                if world=="M":
                    ref=opt.suns[0][0],opt.views[0],law,k
                    rho=rho*light(sx,sy,*ref)/light(0.,0.,*ref)
                require(np.all((rho>0)&(rho<1)),"invalid albedo")
                channel=[]
                for turn in range(1+j):
                    lum=light(p.zx,p.zy,opt.suns[turn][j],opt.views[j],law,k)
                    channel.append(np.mean(lum*rho,axis=(-1,-2)))
                clean.append(channel)
            for turn in (0,1):
                images=np.stack((clean[0][0],gain*clean[1][turn]))+noise
                require(images.shape==(2,N,N) and np.isfinite(images).all() and
                        images.min()>0.,"invalid radiometry")
                images.flags.writeable=False
                record=dict(law=law,turn=turn,world=world,truth=depth,
                            image=sample_digest(images))
                scenes.append((record,images))
    require(len(scenes)==(16 if flat_only else 56),"count")
    order=stream(seed,7,pilot).permutation(len(scenes))
    return shape,[scenes[i] for i in order]
