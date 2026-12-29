"""E071. Load previously sealed photographic proposals without scoring information."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT, REC, HERE, source, sha, need, load, save, files
from starts66 import verify_roots

R=REC.parent/'reviews'
KERNELS=('solid_paths','sheet_paths','solid_local','sheet_local')
EARLY=('full','hard')
NAMES=(*KERNELS,*('same_'+k for k in KERNELS),*EARLY)


def sources():
    obj=source()
    for p in (HERE/'starts71.py',HERE/'starts66.py',R/'R329/birth.py',R/'R342/birth2.py',
              R/'R350/birth3.py',R/'R350/results.json',R/'R352/early.py',R/'R352/results.json',
              REC.parent/'protocols/E071_体核交叉.md',REC.parent/'protocols/E071.json'):
        obj[p.relative_to(ROOT).as_posix()]=sha(p)
    return obj


def inputs(base,tag,name,h):
    fn=base/(tag+'_'+name+'.npz')
    need(sha(fn)==h,'proposal '+name)
    with np.load(fn,allow_pickle=False) as obj:
        data={k:obj[k] for k in ('xyz','scale','quat','alpha','gray')}
    need(sha(fn)==h,'input changed')
    return data,verify_roots(data)


def paired(src350,src352,out):
    a=load(R/'R350/results.json')
    b=load(R/'R352/results.json')
    need(b['input_sha256']==a['source_sha256']==load(REC/'E044/predictions.json')['views']['A_30']['input_sha256'],'pair')
    cfg=dict(source=b['input_sha256'],code=sources(),files={},rows={},unchanged={})
    fields={}
    keys={}
    for k in KERNELS:
        fields[k],keys[k]=inputs(src350,'R350',k,a['fields'][k]['sha256'])
    for k in EARLY:
        fields[k],keys[k]=inputs(src352,'R352',k,b[k]['sha256'])
    tier=fields['full']['alpha'].reshape(-1)>=.25
    need(all(np.array_equal(v[tier],fields['hard'][j]) for j,v in fields['full'].items()),'tier1')
    common=np.unique(keys['solid_local'])
    for k in KERNELS:
        common=np.intersect1d(common,keys[k],assume_unique=True)
    need(len(common)==16878,'incomplete intersection')
    cfg['paired']=int(len(common))
    for k in KERNELS:
        order=np.argsort(keys[k])
        idx=order[np.searchsorted(keys[k][order],common)]
        fields['same_'+k]={j:v[idx].copy() for j,v in fields[k].items()}
    fixed=fields['same_solid_local']
    for k in KERNELS:
        sample=fields['same_'+k]
        sample.update(gray=fixed['gray'],alpha=fixed['alpha'])
        need(np.array_equal(verify_roots(sample),common),'correspondence')
        cfg['unchanged'][k]=int((sample['xyz'][:,2]==fixed['xyz'][:,2]).sum())
    need(not out.exists(),'new dir')
    out.mkdir(parents=True)
    for name in NAMES:
        fn=out/(name+'.npz')
        np.savez(fn,**fields[name])
        cfg['files'][name]=sha(fn)
        cfg['rows'][name]=len(fields[name]['xyz'])
    save(out/'starts.json',cfg)
    print(cfg['rows'],cfg['unchanged'],sha(out/'starts.json'))


def seal(starts,run):
    f=starts/'starts.json'
    need(sha(f)==sha(REC/'E071/starts.json'),'wrong initial file')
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
    if len(sys.argv)==5 and sys.argv[1]=='paired':
        paired(*map(Path,sys.argv[2:]))
    elif len(sys.argv)==4 and sys.argv[1]=='seal':
        seal(*map(Path,sys.argv[2:]))
    else:
        raise SystemExit('paired R350_DIR R352_DIR NEW_DIR | seal STARTS RUN')
