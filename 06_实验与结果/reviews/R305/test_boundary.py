"""Small artificial images only. Sanity checks independent of POLAR and scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from predict import cv, np, need, RANGES


def test_boundary():
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    right = np.random.default_rng(305).integers(0,256,(24,576),dtype=np.uint8)
    left = np.roll(right,123,axis=1)
    flat = np.full_like(left,128)
    for arm,(m,h) in RANGES.items():
        engine = cv.StereoSGBM_create(m,h-m+1,5,8*25,32*25,1,31,10,100,2,
                                      cv.STEREO_SGBM_MODE_SGBM)
        d = engine.compute(left,right)
        invalid = 16*(m-1)
        need(np.all(d[:,:h+1]==invalid) and np.all(abs(d[:,h+1:]-123*16)<8),arm)
        constant = engine.compute(flat,flat)
        need(set(np.unique(constant))=={invalid,m*16},arm)
        need(np.all(constant[:,400:573]==m*16),"common artificial core")
        alias = []
        x = np.arange(576)
        for period in (16,64):
            l = right[:,(x-128)%period].copy()
            r = right[:,x%period].copy()
            a = engine.compute(l,r)[:,400:560]
            expected = m if period==16 else (64 if m<=64 else 128)
            need(np.all((16*expected<=a)&(a<=16*expected+1)),"periodic mechanism")
            need(np.array_equal(l[:,398:562],r[:,334:498]) and
                 np.array_equal(l[:,398:562],r[:,270:434]),"zero SAD at both")
            alias.append((a.min()/16,a.max()/16))
        print(arm,h+1,int(np.sum(constant==16*m)),int(np.sum(constant[:,400:573]==16*m)),alias)
    q = np.arange(32*16,400*16,dtype=np.int32)
    x = 400
    need(np.array_equal((16*x-q+8)//16,np.floor(x-q/16+.5)),"nearest rule")
    need(not np.array_equal((16*x-q+8)//16,np.rint(x-q/16)),"half ties")


if __name__=="__main__":
    test_boundary()
