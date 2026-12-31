"""R364 无实拍夹具，仅在内存中验证原函数观察点和解码语义。"""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'05_算法代码/ellipsoid_gs'))
import predict74 as t
import numpy as np


def test_capture():
    h,w = 24,160
    y,x = np.mgrid[:h,:w]
    a = .5+.15*np.cos(x*.41+y*.7)+.17*np.sin(.11*x-.4*y)
    b = np.roll(a,-69,axis=1)
    raw = np.where((x>=72)&(x%5!=0),69.125,np.nan)
    p = t.match.photo_candidates(a,b,original=raw)
    p = t.match.with_field(p,np.full_like(a,68.875))
    s = np.zeros((h,w,2))
    s[...,0] = .03
    s[::4,:,1] = np.nan
    s[2::4,:,0] = .8
    r,tr,sample = t.Capture(p).run(p,s)
    assert sys.getprofile() is None
    ref = t.match.match(p,s,details=True)
    for k in ('disparity','winner','reason','zeroed'):
        np.testing.assert_array_equal(getattr(ref,k),getattr(r,k))
    assert r.counts==ref.counts and r.counts['samples']==196*p.usable.sum()
    assert (r.winner>=0).any() and (r.winner<0).any()
    fb = t.fallback(p,r)
    assert not ((fb>=0)&(r.winner>=0)).any()
    idx = np.where(r.winner>=0)
    np.testing.assert_array_equal(r.disparity[idx],tr['estimate'][(*idx,r.winner[idx])])
    u,v,k = sample['x'],sample['y'],sample['slot']
    assert len(u)>0 and sample['xr'].shape==sample['right'].shape==(len(u),4,49)
    base = u-p.candidates[v,u,k]
    np.testing.assert_array_equal(sample['xr'][:,:3,24],base[:,None]-[0.,-1.,1.])
    for j in range(4):
        coord = sample['xr'][:,j]
        lower = np.floor(coord).astype(int)
        upper = np.ceil(coord).astype(int)
        row = v[:,None]+np.repeat(np.arange(-3,4),7)
        val = b[row,lower]+(coord-lower)*(b[row,upper]-b[row,lower])
        np.testing.assert_array_equal(sample['right'][:,j],val-val.mean(1,keepdims=True))
    print('synthetic: original and observed equal, four samples checked',len(u))


if __name__=='__main__':
    t.cv2.setNumThreads(1)
    t.cv2.ocl.setUseOpenCL(False)
    t.frozen_reference(True)
    test_capture()
