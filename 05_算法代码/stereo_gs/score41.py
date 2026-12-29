"""Metric functions for E041. No torch or GPU import."""
import numpy as np
from scene41 import K, surface, masks

def depth_summary(z, ref, valid):
    m=masks()
    line={}
    for name,roi in m.items():
        ok=roi&valid
        line['n_'+name]=int(ok.sum())
        line['coverage_'+name]=float(ok.sum()/roi.sum())
        if ok.any():
            line['mae_'+name]=float(np.abs(z[ok]-ref[ok]).mean())
    if all(line['coverage_'+i]>=.90 for i in ('core','rim','local','grid')):
        for key in ('core','rim'):
            ok=m[key]&valid
            line[key]=float(z[ok].mean())
            line['ref_'+key]=float(ref[ok].mean())
        line['depth']=line['core']-line['rim']
        line['target']=line['ref_core']-line['ref_rim']
        line['signed']=line['depth']-line['target']
        line['error']=abs(line['signed'])
    return line

def score(z, a, harmonic, pos, amp):
    z,a,harmonic,pos=(x.astype(float) for x in (z,a,harmonic,pos))
    if not all(np.isfinite(x).all() for x in (z,a,harmonic,pos)):
        raise ValueError('Non-finite reconstruction')
    uv=K.grid()
    ref=surface(*uv,amp)
    valid=a>=.1
    out=depth_summary(z,ref,valid)
    out['minimum_weight']=float(a[masks()['grid']].min())
    out['harmonic_error']=depth_summary(harmonic,ref,valid).get('error')
    centers=depth_summary(pos[:,:,2],ref,np.ones_like(valid))
    for key in ('depth','error','mae_grid','mae_local'):
        out['center_'+key]=centers[key]
    return out
