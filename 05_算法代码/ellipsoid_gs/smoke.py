"""Small synthetic tests; no camera files, GPU or scan needed."""
import numpy as np
from scipy.spatial.transform import Rotation
from field import Rig, create, validate, split_np, covariance


def run():
    rng=np.random.default_rng(6262)
    k=Rig(45,31,31.,33.,23.8,17.6,1.3)
    y,x=np.indices((31,45))
    d=10.+y*.05-x*.08
    d[3:9,13:20]=np.nan
    out=create(k,d,rng.uniform(0.,1.,size=d.shape))
    n=validate(out)
    uv=k.project(out['xyz'])
    assert n>70 and np.allclose(uv,np.round(uv))
    z=out['xyz'][:,2]
    assert np.allclose(k.fx*k.base/z,d[uv[:,1].round().astype(int),uv[:,0].round().astype(int)])
    q=Rotation.random(n,random_state=rng).as_quat()[:,[3,0,1,2]]
    s=rng.lognormal(size=(n,3))
    axis=rng.integers(0,3,n)
    xyz=out['xyz']
    child,ss=split_np(xyz,s,q,axis)
    delta=child-xyz[:,None,:]
    assert np.allclose(child.mean(1),xyz)
    err=np.max(abs(covariance(q,s)-covariance(q,ss)-delta.transpose(0,2,1)@delta/2))
    assert err<1.e-10
    import torch
    from train_core import rotation
    R=rotation(torch.from_numpy(q)).numpy()
    assert np.allclose(R,Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix())
    bad=out.copy()
    bad['scale']=-out['scale']
    try:
        validate(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('negative scale passed')
    print('verified',n,'seeds and equal-mass splits; max variance diff',err)


if __name__=='__main__':
    run()
