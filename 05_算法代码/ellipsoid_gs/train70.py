"""E070. Six already disclosed T11 acquisitions. The trainer cannot see the scoring root."""
from pathlib import Path
import sys
import numpy as np
import torch
import cv2
from train import (stereo, Rig, sha, REC, HERE, ROOT, need, save, load, files, cameras, create,
                   tensor, load_graphdeco)
from train69 import train69, build_weights, sources as sources69

VIEWS=tuple(a+'_'+b for a in 'ABC' for b in ('30','270'))
ARMS=('D','G','U')


def sources():
    s=sources69()
    for f in (HERE/'train70.py',HERE/'train.py',REC.parent/'protocols/E070_跨灯与机位.md',
              REC.parent/'protocols/E070.json',REC/'E042/predictions.json',REC/'E069/predictions.json'):
        s[f.relative_to(ROOT).as_posix()]=sha(f)
    return s


def acquire(path,v):
    lock=load(REC/'E042/predictions.json')
    need(sha(path)==lock['views'][v]['input_sha256']==load(REC/'E044/predictions.json')['views'][v]['input_sha256'],'input')
    with np.load(path,allow_pickle=False) as src:
        left,right,ml,mr=[src[k] for k in ('left','right','valid_left','valid_right')]
        K,b=src['K'],float(src['baseline_m'])
    need(np.array_equal(K,np.array(lock['K'])) and b==lock['baseline_m'],'calibration')
    sl=np.s_[408:793,326:1607]
    cam=Rig(1281,385,float(K[0,0]),float(K[1,1]),float(K[0,2])-326,float(K[1,2])-408,b)
    d=stereo(left,right,ml,mr)[sl]
    images=np.sqrt(np.stack([left[sl],right[sl]]).astype(np.float32)/4095.)
    support=np.stack([ml[sl],mr[sl]]).astype(bool)
    ok=support.copy()
    ok[0,:,:368]=False
    ok[1,:,-368:]=False
    need(d.shape==images[0].shape==(385,1281),'input shape')
    return cam,d,images,ok,tensor(support).bool()


def one_view(gs,infile,v,out):
    torch.manual_seed(62)
    np.random.seed(62)
    k,d,images,ok,support=acquire(infile,v)
    initial=create(k,d,images[0])
    cams=cameras(k,gs)
    weights=build_weights(tensor(d),tensor(ok),tensor(images),support)
    out.mkdir()
    raw,good,gate=weights[:3]
    np.savez(out/'prior.npz',raw=raw.cpu().numpy(),gate=gate.cpu().numpy())
    for arm in ARMS:
        train69(k,initial,cams,images,ok,support,arm,out/arm,weights)
    with np.load(out/'D/final_view.npz',allow_pickle=False) as f:
        z=f['z'].astype(float)
        alpha=f['alpha']
    w=gate.cpu().numpy().astype(float)
    prior=np.divide(k.fx*k.base,d,out=np.zeros_like(z),where=np.isfinite(d)&(d>0),dtype=float)
    inside=(w>0)&np.isfinite(z)&(z>0)&(alpha>0)&(alpha<=1)
    fused=z.copy()
    fused[inside]=w[inside]*prior[inside]+(1.-w[inside])*z[inside]
    need(np.array_equal(fused[~inside],z[~inside]),'changed outside gate')
    np.savez(out/'F.npz',z=fused,alpha=alpha)
    return dict(input=sha(infile),n=len(initial['xyz']),gate=int((w>0).sum()),camera=vars(k))


def main(inputs,out):
    need(not out.exists(),'new run only')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    gs=load_graphdeco()
    out.mkdir(parents=True)
    cfg=dict(code=sources(),seed=62,arms=list(ARMS),torch=torch.__version__,opencv=cv2.__version__,
             numpy=np.__version__,device=torch.cuda.get_device_name(),views={})
    for v in VIEWS:
        print(v,flush=True)
        cfg['views'][v]=one_view(gs,inputs/(v+'.npz'),v,out/v)
        save(out/'settings.json',cfg)
    need(cfg['code']==sources(),'training source changed')
    save(out/'predictions.json',dict(config=cfg,files=files(out)))
    print(sha(out/'predictions.json'))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
