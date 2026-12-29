"""E058. Apply the photo-only semantic partition and the E049 scoring support after lock."""
from pathlib import Path
import sys
import numpy as np
from trial58 import signature,PROPOSALS,TOPS,KEYS,REC,save,load,need
from transfer58 import decisions
from patch57 import STATES
from score57 import imports
sys.path.insert(1,str(REC.parent/'reviews/R278'))
from terrain278 import masks

REGIONS=('full','lower','band','other','unresolved','upper')
LAYERS=('all','fine','gross','rescue','risk','common','same')
POOLS=('T',)+PROPOSALS

def extract(r,k,run,a):
    cols={j:[] for j in ['state','d','measure']}
    for i,top in enumerate(TOPS):
        with np.load(run/f'{k}_{top}.npz',allow_pickle=False) as pkt:
            ids=pkt['ids']
            rev=np.full(96*1936,-1,dtype=int)
            rev[ids]=np.arange(len(ids))
            ix=rev.reshape(96,-1)[16:80,r.START:r.END]
            need(np.array_equal(ix>=0,np.isfinite(a['disp'][i])),'same input')
            ids=ix[a['all'][i]]
            for name in cols:
                cols[name].append(pkt[name][ids])
    return {n:np.concatenate(v) for n,v in cols.items()}

def part(r,paths,k,lock,run,region):
    base=paths[0]
    ref=r.reference(base,k[0],lock[0])
    a=r.pair_data(k,paths,lock,ref)
    m=a['all']
    gt,dr=(r.crop(q)[m] for q in ref[1:])
    fields=extract(r,k,run,a)
    d=fields['d']
    s=fields['state']
    scores=fields['measure']
    with r.archive(base/'run/inputs'/(k+'.npz'),lock[1][k]['input_sha256']) as f:
        fb=float(f['K'][0,0])*float(f['baseline_m'])
    need(np.array_equal(d[:,0],a['disp'][m]),'same base')
    regions=dict(full=np.ones(len(d),bool))
    for reg in REGIONS[1:]:
        regions[reg]=r.crop(region[reg])[m]
    e=a['ez'][m]
    e0=np.abs(e)
    fine=a['fine'][m]
    big=a['gross'][m]
    need(np.array_equal(big,e0>1),'same gross')
    c0=scores[:,0,0]
    common=(d[:,2:]>0).all(axis=1)
    same=d[:,PROPOSALS.index('N')+2]>0
    results=[]
    for i,arm in enumerate(POOLS,1):
        prop=d[:,i]
        has=prop>0.
        dz=np.where(has,fb/np.maximum(prop,1.)-gt,np.inf)
        dp=np.where(has,abs(prop-dr),np.inf)
        moves=decisions(d[:,0],prop,s[:,0]==8,c0,scores[:,i])
        jump=moves['M']
        near=jump&(prop>d[:,0])
        distant=jump&~near
        ok=jump&(abs(dz)<.05)
        rescue=big&ok
        risk=(e0<.05)&jump&(abs(dz)>.05)
        valid=jump&np.isfinite(c0)&np.isfinite(scores[:,i,0])
        clean=jump&np.isfinite(scores[:,i,1])
        flags=dict(has=has,near=near,far=distant,local=valid,cross=clean,precise=ok,
                   deep=(e>1),shallow=(e<-1),jump=jump,raw_gross=big,
                   raw_one=abs(d[:,0]-dr)<=1,pro_one=dp<=1,pro_50=abs(dz)<.05,
                   pro_meter=abs(dz)<=1,rescue=rescue,risk=risk,
                   rescued_possible=big&jump&(abs(dz)<=1))
        sums=dict(raw_error=e0,prop_error=np.where(has,abs(dz),0.),
                  prop_pixel=np.where(has,dp,0.),prop_bias=np.where(has,dz,0.))
        for name,on in moves.items():
            if name not in ('H','M','E') and arm!='N':
                continue
            err=np.where(on,abs(dz),e0)
            flags.update({name+'_move':on,name+'_fixed':on&big&(err<=1),
                          name+'_new':on&~big&(err>1),name+'_gross':err>1,
                          name+'_hit':on&rescue,name+'_harm':on&risk,
                          name+'_moved_far':on&distant})
            sums[name+'_error']=err
        groups=dict(all=np.ones(len(d),bool),fine=fine,gross=big,rescue=rescue,risk=risk,
                    common=common,same=same)
        if arm=='T':
            for j,st in enumerate(STATES):
                flags['base_'+st]=s[:,0]==j
                flags['alt_'+st]=s[:,1]==j
                flags['base_deep_'+st]=(s[:,0]==j)&(e>1)
        for reg,where in regions.items():
            for name,group in groups.items():
                ids=np.flatnonzero(where&group)
                row=dict(pair=k,area=reg,pool=arm,layer=name,n=len(ids))
                row.update({key:int(v[ids].sum()) for key,v in flags.items()})
                row.update({key:float(v[ids].sum()) for key,v in sums.items()})
                results.append(row)
    return results

def main(base,photo,e49,run,dest):
    need(not dest.exists(),'new destination')
    need(signature(run)==load(REC/'E058/predictions.json')==load(run/'predictions.json'),'lock')
    r=imports()
    lock=r.locks()
    regions={k:masks(k) for k in 'AB'}
    records=[]
    for k in KEYS:
        records+=part(r,(base,photo,e49),k,lock,run,regions[k[0]])
        print('scored',k,flush=True)
    save(dest,dict(rows=records))

if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('POLAR_BASE E044_PRED E049_RUN E058_RUN SCORES_NEW')
    main(*map(Path,sys.argv[1:]))
