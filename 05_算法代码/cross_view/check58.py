"""Independent small-scene check by dense S-ray/3-D plane intersections."""
import sys
import numpy as np
from scipy.ndimage import map_coordinates
from transfer58 import Transfer,sensor,decisions

def brute(p,d,k,b,pose):
    # No donor homography, projected bounding box or inverse footprint formula here.
    h,w=d.shape
    fb=k[0,0]*b
    R=pose[:3,:3]
    t=pose[:3,3]
    yy,xx=np.indices(d.shape)
    inv=np.linalg.inv(k)
    s=np.column_stack([xx.ravel(),yy.ravel(),np.ones(h*w)])@inv.T
    rays=s@R
    origin=-t@R
    out=np.full((6,h*w),-1.)
    found=[]
    for y in range(3,h-3):
        for x in range(3,w-3):
            z=d[y-1:y+2,x-1:x+2]
            dd=d[y,x]
            if not np.isfinite(z).all() or np.ptp(z)>2:continue
            first=p[0,y-3:y+4,x-3:x+4]
            second=p[1,y-3:y+4,x-int(dd)-3:x-int(dd)+4]
            assert int(dd)==dd and dd<x-3
            ok=np.corrcoef(first.ravel(),second.ravel())[0,1]>=.8
            center=R@(inv@[x,y,1.])*(fb/dd)+t
            u,v=(k@center)[:2]/center[2]
            j,i=np.floor([u+.5,v+.5]).astype(int)
            if ok and 0<=j<w and 0<=i<h and 64<=fb/center[2]<=367:
                out[2,i*w+j]=max(out[2,i*w+j],fb/center[2])
            for flat in (False,True):
                if flat and not ok:continue
                a,c=(0.,0.) if flat else ((z[:,2]-z[:,0]).mean()/4,(z[2]-z[0]).mean()/4)
                normal=k.T@[a,c,dd-a*x-c*y]
                depth=(fb-normal@origin)/(rays@normal)
                point=depth[:,None]*rays+origin
                uv=(point@k[:2].T)/point[:,2,None]
                rr=np.square(uv-[x,y]).sum(axis=1)
                ds=fb/depth
                good=(rr<=1.+1e-12)&(ds>=64)&(ds<=367)&(point[:,2]>0)
                if flat:
                    out[3,good]=np.maximum(out[3,good],ds[good])
                else:
                    out[0,good]=np.maximum(out[0,good],ds[good])
                    if ok:
                        out[1,good]=np.maximum(out[1,good],ds[good])
                        found.extend(zip(np.flatnonzero(good),ds[good],rr[good]))
    for i in {row[0] for row in found}:
        tmp=[(v,np.exp(-2*e)) for j,v,e in found if i==j and v>=out[1,i]-1]
        ds,weight=zip(*tmp)
        out[4,i]=np.average(ds,weights=weight)
        out[5,i]=np.mean(ds)
    return out.reshape(6,h,w)

def run(lib):
    m=Transfer(lib)
    rng=np.random.default_rng(5801)
    h,w=80,174
    k=np.array([[396.,0.,88.5],[0.,396.,46.5],[0.,0.,1.]])
    b=.25
    d=np.full((h,w),np.nan)
    q=rng.random((2,h,w),dtype=np.float32)
    valid=np.ones_like(q,bool)
    z0=85
    q[1,:,:w-z0]=q[0,:,z0:]
    d[22:29,116:127]=z0
    d[24,123]+=1
    d[34:39,107:115]=80
    photo=sensor(q,valid)
    e=0.
    for _ in range(8):
        pose=np.eye(4)
        a=rng.uniform(-.04,.04)
        c,s=np.cos(a),np.sin(a)
        pose[:3,:3]=[[c,0.,s],[0.,1.,0.],[-s,0.,c]]
        pose[:3,3]=rng.uniform(-.05,.05,3)
        out,stats=m.project(photo,d,k,k[0,0]*b,pose)
        ref=brute(q,d,k,b,pose)
        assert (out>0).any(axis=(1,2)).all()
        assert stats['smooth']>stats['selected']>0
        np.testing.assert_allclose(out,ref,atol=5.e-10,rtol=0.)
        e=max(e,np.abs(out-ref).max())
    print('8 poses and six projection rules, max difference',e)
    # Cross-camera patch through an independently generated homologous grid.
    u,v=119,27
    rot=np.eye(4)
    rot[:3,3]=[.012,.004,.03]
    pred=m.score(photo,photo,np.array([v*w+u]),np.array([85.]),k,b,rot)[0]
    off=np.mgrid[-3:4,-3:4].reshape(2,-1).T*.004
    xyz=(k[0,0]*b/85.)*(np.linalg.inv(k)@[u,v,1.])+np.column_stack((off,np.zeros(49)))
    vals=[]
    for mat,shift in ((np.eye(4),0),(rot,0),(rot,24)):
        at=xyz+mat[:3,3]
        uv=(at@k[:2].T)/at[:,2,None]
        vals.append(map_coordinates(q[0].astype(float),(uv+[0,shift]).T[::-1],order=1))
    expected=np.corrcoef(vals)[0]
    np.testing.assert_allclose(pred,expected,atol=2.e-10,rtol=0.)
    empty=sensor(q,np.zeros_like(valid))
    assert (m.project(empty,d,k,k[0,0]*b,rot)[0][1:]==-1).all()
    mov=decisions(85.,np.array([82.,82.,88.,-1.,86.,82.]),
                  np.array([0,1,0,0,1,1],bool),np.array([.5,.5,.5,.5,.5,.8]),
                  np.array([[.91,.7,.3]]*6))
    assert list(np.flatnonzero(mov['H']))==[1,2] and list(np.flatnonzero(mov['D']))==[0,1,2,5]
    assert not mov['X'].any()
    print('projective photometry, invalid support and directional guards passed')

if __name__=='__main__':
    run(sys.argv[1])
