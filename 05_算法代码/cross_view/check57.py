"""Deterministic E057 checks against direct 3-D projection and independent quadrature."""
import sys
import itertools
import numpy as np
from scipy.ndimage import map_coordinates
from patch57 import Match,project,decisions,at_image,predict,candidates

def run(lib):
    rng=np.random.default_rng(57)
    w,h=210,153
    a,b=[rng.random((h,w),dtype=np.float32) for _ in 'ab']
    m=np.ones((h,w),np.uint8)
    k=np.array([[1000.,0,105],[0,1000,75],[0,0,1]])
    tilt=.23
    c,s=np.cos(tilt),np.sin(tilt)
    pose=np.array([[c,.0,s,-.56],[0,1.,0,.015],[-s,0,c,.20],[0.,0.,0.,1.]])
    xy=np.array(list(itertools.product(range(-3,4),repeat=2)),float)*.004
    pts=np.column_stack((xy,np.zeros(len(xy))))
    im=[a,b]
    mat=[np.eye(4),pose]
    def exact(center,j):
        xyz=(center+pts)@mat[j][:3,:3].T+mat[j][:3,3]
        return (xyz@k[:2].T)/xyz[:,2,None]
    def vals(uv,idx,l):
        if l is None:
            return map_coordinates(im[idx].astype(float),uv.T[::-1],order=1)
        vals=0.
        for i,j in itertools.product((-1,0,1),repeat=2):
            q=uv+(np.array([i,j])*np.sqrt(3.))@l.T
            vals+=((1 if i else 4)*(1 if j else 4)/36)*map_coordinates(
                im[idx].astype(float),q.T[::-1],order=1)
        return vals
    lib=Match(lib)
    maximum=0.
    for _ in range(10):
        ray=np.array([*rng.uniform(-.009,.009,2),1.])
        z=rng.uniform(2.20,2.72,2)
        p=z[:,None]*ray
        q=p@pose[:3,:3].T+pose[:3,3]
        charts=np.stack([at_image(p,k,np.eye(3)),at_image(q,k,pose[:3,:3])],axis=1)
        scores=lib.evaluate(a,b,m,m,charts[None])[0]
        js=charts[:,:,2:6].reshape(2,2,2,2)
        r=.49*np.linalg.norm(np.linalg.inv(js),ord=2,axis=(-1,-2))**2
        np.testing.assert_allclose(r.max(1),scores[:,5],rtol=1e-10)
        for i in range(2):
            for mode in range(5):
                pair=[]
                for j in range(2):
                    centers=exact(p[i],j)
                    l=None
                    if mode==4 and j:
                        centers[:,1]+=24.
                    if mode in (1,2):
                        scale=r.max() if mode==1 else r[i].max()
                        J=js[i,j]
                        cov=scale*J@J.T-.49*np.eye(2)
                        e,v=np.linalg.eigh(cov)
                        l=(v*np.sqrt(e.clip(0)))@v.T
                    if mode==3:
                        l=np.eye(2)
                    pair.append(vals(centers,j,l))
                ref=np.corrcoef(*pair)[0,1]
                assert np.isfinite(scores[i,mode]) and abs(scores[i,mode]-ref)<1e-7
                maximum=max(maximum,abs(scores[i,mode]-ref))
        blank=lib.evaluate(a,b,np.zeros_like(m),m,charts[None])
        assert np.isnan(blank[:,:,:5]).all()
    print('100 comparisons, maximum absolute discrepancy',maximum)
    # Include both signs of the depth residual, borders, invalid samples and missing data.
    dom=np.ones((2,h,w),bool)
    flat=np.full((h,w),10.)
    rays=np.tile([0.,0.,1.],(7,1))
    di=np.array([0,6,8,10,12,14,201.])
    fg,dm,_=project(rays,di,k,20.,np.eye(4),dom,flat)
    assert list(fg)==[0,6,7,7,7,8,2] and np.allclose(dm[1:-1],[-4,-2,0,2,4])
    flip=np.eye(4)
    flip[2,3]=-10
    assert list(project(rays,di,k,20.,flip,dom,flat)[0])==[0]+[1]*6
    for f,val in [(np.nan,4),(20.,5)]:
        flat[74,104]=f
        assert project(rays,di,k,20.,np.eye(4),dom,flat)[0][2]==val
    dom[1,75,95]=False
    assert project(rays,di,k,20.,np.eye(4),dom,flat)[0][3]==3
    ev=np.zeros((7,2,6))
    ev[:,1,:5]=.23
    ev[4,1,1]=-.07
    ev[5,1,1]=np.nan
    moves,_,_,_,_=decisions(np.array([6,8,8,8,8,8,0]),np.array([7,6,7,8,7,7,7]),ev)
    assert np.flatnonzero(moves['G']).tolist()==[2,4,5]
    assert np.flatnonzero(moves['H']).tolist()==[2]
    assert not moves['F'][0] and not moves['F'][1]
    ds=candidates(np.array([8.,25.]),np.array([10.,30.]),np.array([[6,4],[29,35]]))
    assert ds.tolist()==[[8.,4.,-1.],[25.,29.,30.]]
    # Duplicate identical alternatives across T and P; each should have identical evidence.
    ids=np.array([75*w+105,73*w+112])
    ones=np.ones_like(dom)
    dv=np.full((h,w),10.)
    maps=predict(lib,ids,0,np.array([[13.,14.]]*2),(a,m,dv,dv+3),(a,ones,dv),
                 k,20.,np.eye(4),step=1)
    assert np.array_equal(maps['state'],[[7,8,8]]*2)
    assert np.allclose(maps['evidence'][:,0],maps['evidence'][:,1],equal_nan=True)
    assert np.allclose(maps['evidence'][:,:,:,:4],1.)
    print('E057 states, all stale/missing safeguards and duplicated pool passed')

if __name__=='__main__':
    run(sys.argv[1])
