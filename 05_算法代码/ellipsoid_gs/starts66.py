"""E066 crossed-opacity sealed paired starts. No outside depth maps or evaluator inputs."""
from pathlib import Path
import sys

import cv2
import numpy as np

from train import (ROOT, REC, HERE, source, read, validate, observations, Rig,
                   sha, need, load, save, files)

BIRTH=REC.parent/'reviews/R329'
sys.path.insert(0,str(BIRTH))
import birth
PATHS=REC.parent/'reviews/R342'
sys.path.insert(0,str(PATHS))
import birth2
KERNELS=('paths','local')
NAMES=(*KERNELS,'both_paths','both_local','geo_paths','geo_local','alpha_paths','alpha_local')


def sources():
    obj=source()
    for p in (HERE/'starts66.py',PATHS/'birth2.py',PATHS/'PLAN.md',BIRTH/'birth.py',BIRTH/'PLAN.md',REC/'E062/predictions.json',
              REC.parent/'protocols/E066_路径与置信度.md',REC.parent/'protocols/E066.json'):
        obj[p.relative_to(ROOT).as_posix()]=sha(p)
    return obj


def verify_roots(a):
    n=len(a['xyz'])
    validate(dict(**a,id=np.arange(n),parent=np.full(n,-1),born=np.zeros(n,dtype=int)))
    k=Rig(1281,385,2073.606492738691,2073.606492738691,640.2096481323242,
          192.082389831543,.30156027102057065)
    uv=k.project(a['xyz'].astype(float))
    u,v=np.rint(uv).astype(int).T
    need(abs(uv-np.rint(uv)).max()<.001 and u.min()>=0 and u.max()<k.width and
         v.min()>=0 and v.max()<k.height,'grid')
    code=v*k.width+u
    need(len(np.unique(code))==n,'duplicate')
    return code


def paired(inp,out):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    need(not out.exists(),'new starts required')
    out.mkdir(parents=True)
    pair=birth.load(inp)
    fields={}
    codes=[]
    cfg=dict(code=sources(),source=sha(inp),arms={},files={})
    for name in KERNELS:
        a,_,info=birth2.initialize(pair,name)
        codes.append(verify_roots(a))
        fields[name]=a
        cfg['arms'][name]=info
    common,i,j=np.intersect1d(*codes,assume_unique=True,return_indices=True)
    need(len(common)>0,'empty intersection')
    for key,idx in zip(KERNELS,(i,j),strict=True):
        fields['both_'+key]={k:a[idx] for k,a in fields[key].items()}
        need(np.array_equal(verify_roots(fields['both_'+key]),common),'misaligned')
    cfg['paired']=int(len(common))
    f,g=[fields['both_'+s] for s in KERNELS]
    cfg['changed_z']=int(np.count_nonzero(f['xyz'][:,2]!=g['xyz'][:,2]))
    cfg['changed_gray']=int(np.count_nonzero(f['gray']!=g['gray']))
    cfg['changed_alpha']=int(np.count_nonzero(f['alpha']!=g['alpha']))
    fields['alpha_paths']={**f,'alpha':g['alpha']}
    fields['alpha_local']={**g,'alpha':f['alpha']}
    fields['geo_paths']={**fields['alpha_paths'],'gray':g['gray']}
    fields['geo_local']={**fields['alpha_local'],'gray':f['gray']}
    for name,ref in [('geo_paths',g),('geo_local',f)]:
        need(all(np.array_equal(fields[name][k],ref[k]) for k in ('gray','alpha')),'appearance')
    for name in NAMES:
        fn=out/(name+'.npz')
        np.savez(fn,**fields[name])
        cfg['files'][name]=sha(fn)
    save(out/'starts.json',cfg)
    print(cfg['files'],cfg['paired'],cfg['changed_z'],sha(out/'starts.json'))


def seal(starts,run):
    f=starts/'starts.json'
    need(sha(f)==sha(REC/'E066/starts.json'),'wrong initial file')
    meta=load(f)
    need(meta['code']==sources(),'training code drift')
    cases={}
    for name in NAMES:
        sub=run/name
        lock=load(sub/'predictions.json')
        cfg=lock['config']
        need(cfg['code']==source() and cfg['method']==['adaptive'] and
             sha(starts/(name+'.npz'))==meta['files'][name]==cfg['initial'] and
             cfg['inputs']==meta['source'] and lock['files']==files(sub),'run mismatch '+name)
        cases[name]=sha(sub/'predictions.json')
    all_files={p.relative_to(run).as_posix():sha(p) for p in sorted(run.rglob('*'))
               if p.is_file() and p!=run/'predictions.json'}
    save(run/'predictions.json',dict(config=dict(code=meta['code']),cases=cases,files=all_files,starts=sha(f)))
    print(sha(run/'predictions.json'))


if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1] not in ('paired','seal'):
        raise SystemExit('paired CAMERA_INPUT NEW_STARTS | seal STARTS RUN')
    (paired if sys.argv[1]=='paired' else seal)(*map(Path,sys.argv[2:]))
