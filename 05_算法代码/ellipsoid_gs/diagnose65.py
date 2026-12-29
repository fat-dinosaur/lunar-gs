"""E065 secondary measurements on previously sealed predictions. No optimiser is loaded."""
from pathlib import Path
import sys
import numpy as np

from field import read, covariance
from archive_field import REC, load, save, need, sha, CHALLENGE

sys.path.insert(0,str(CHALLENGE))
from score333 import load_scene, bands, F, CX, CY


def diagnose(root,polar):
    frozen=load(REC/'E065/predictions.json')
    need(all(sha(root/k)==v for k,v in frozen['files'].items()),'forecast mismatch')
    scene=load_scene(polar)
    m=scene.domains(bands()['pooled'])['main']
    f=m & scene.fine
    c=m & scene.coarse
    need((int(m.sum()),int(f.sum()),int(c.sum()))==(75660,50703,7785),'domain')
    out=dict(gate={},field={},grad={})
    for stage in ('init','final'):
        with np.load(root/'PDSA'/(stage+'_gate.npz'),allow_pickle=False) as g:
            w=g['gate'].astype(float)
        need(np.isfinite(w).all() and 0<=w.min()<=w.max()<=1,'weights')
        out['gate'][stage]={name:dict(n=int(mask.sum()),mean=float(w[mask].mean()),positive=int((w[mask]>0).sum()))
                             for name,mask in [('main',m),('fine',f),('coarse',c)]}
    for arm in ['D','DT','DP','PDSA']:
        stats=load(root/arm/'stats.json')
        out['grad'][arm]=stats['gradients']
        field=read(root/arm/'final.npz')
        r=field['xyz'].astype(float)
        cov=covariance(field['quat'],field['scale'])
        # Conditional axial variance under local perspective conditioning.
        # The null direction dr/dZ through the centre is r/Z, not the unit ray.
        v=r/r[:,2,None]
        t=1/np.einsum('ij,ij->i',v,np.linalg.solve(cov,v[:,:,None])[:,:,0])
        uv=np.rint(v[:,:2]*F+np.array([CX,CY])).astype(int)
        a,b=uv.T
        good=(a>=0)&(a<m.shape[1])&(b>=0)&(b<m.shape[0])
        keep=good.copy()
        keep[good]=f[b[good],a[good]]
        need(keep.sum()>100 and (t>0).all(),'shape')
        out['field'][arm]=dict(centres=int(keep.sum()),sigma_z_mm=1000*float(np.median(np.sqrt(t[keep]))),
                               sigma_min_mm=1000*float(np.median(field['scale'][keep].min(1))),
                               survivors_rotation_deg=stats['phases']['final']['movement']['rotation_deg'])
    return out


if __name__=='__main__':
    root,polar,dest=map(Path,sys.argv[1:])
    need(not dest.exists(),'new destination required')
    save(dest,diagnose(root,polar))
