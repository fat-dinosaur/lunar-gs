"""E057. Scan-dependent layers and risk on the exact E049 support. No selection fitting."""
from pathlib import Path
import sys
import numpy as np
from patch57 import POOLS,FIELDS,STATES,decisions
from trial57 import KEYS,REC,TOPS,HERE,need,save,load,signature
sys.path.insert(1,str(HERE.parent/'ray_search'))
from score56 import imports,domains

def extract(r,k,run):
    local={}
    for top in TOPS:
        with np.load(run/f'{k}_{top}.npz',allow_pickle=False) as data:
            ids=data['ids']
            lookup=np.full(96*1936,-1,dtype=int)
            lookup[ids]=np.arange(len(ids))
            at=lookup.reshape(96,1936)[16:80,r.START:r.END]
            take=at[at>=0]
            local.setdefault('mask',[]).append(at>=0)
            for key in ('state','d','evidence'):
                local.setdefault(key,[]).append(data[key][take])
    return {k:np.stack(v) if k=='mask' else np.concatenate(v) for k,v in local.items()}

def compare(st,ev):
    moves,m,val,eligible,shared=decisions(*st.T,ev)
    exists=st[:,1]!=0
    pred=np.where(exists,np.minimum(st[:,0],st[:,1]),0)
    diag={'available':exists,'eligible':eligible,'common':shared}
    for j,field in enumerate(STATES):
        diag['s_'+field]=pred==j
        diag['base_'+field]=st[:,0]==j
        diag['alt_'+field]=st[:,1]==j
    for j,code in enumerate(FIELDS[:5]):
        diag['image_'+code]=val[:,j]
        diag['support_'+code]=eligible&val[:,j]
    for j,code in enumerate(('D','F','V','I')):
        diag['ahead_'+code]=shared&(m[:,j]>0)
        diag['gain_'+code]=shared&(m[:,j]>m[:,0])
        diag['flip_'+code]=shared&(m[:,0]<=0)&(m[:,j]>0)
    for code,v in moves.items():
        diag['choose_'+code]=v
        diag['common_'+code]=shared&v
    return moves,diag

def stats(k,p,gr,diag,metrics):
    result=[]
    for group,sel in gr.items():
        row=dict(pair=k,pool=p,layer=group,n=int(sel.sum()))
        which=np.flatnonzero(sel)
        for field,v in diag.items():
            row[field]=int(v[which].sum())
        for field,v in metrics.items():
            row[field]=float(v[which].sum())
        result.append(row)
    return result

def scoring(k,p,c,t,z0,z1,dref,gr):
    base=c['d'][:,0]
    j=POOLS.index(p)+1
    d=c['d'][:,j]
    good=d>0
    e0,e1=abs(z0-t),np.where(good,abs(z1-t),np.inf)
    v0,v1=abs(base-dref),np.where(good,abs(d-dref),np.inf)
    st=c['state'][:,[0,j]]
    ev=c['evidence'][:,j-1]
    moves,diag=compare(st,ev)
    need(np.array_equal(good,diag['available']),'alternative')
    need(np.array_equal(gr['gross'],e0>1),'domain')
    better=good&(e1<e0)
    moves.update(oracle=better,alt=good)
    one=(e0<.05)&good
    two=(e0>1)&(e1<.05)
    both=(e0>.05)&(e1>.05)&good
    strict=one&(e1>.05)
    other=good&~(one|two|both)
    # opportunity and risk per scored position, never discarding a failure on another view
    gr=dict(gr,good_raw=one,rescue=two,bad=both,other=other,harm=strict,
            possible=(e0>1)&(e1<=1),eligible=diag['eligible'],
            common=diag['common'],alt=good,photo_common=diag['image_D']&diag['image_F'])
    metrics={}
    for code,choose in moves.items():
        need(not np.any(choose&~good),'invalid switch')
        e=np.where(choose,e1,e0)
        v=np.where(choose,v1,v0)
        for key,count in [('choose',choose),('gross',e>1),('one',v<=1),('rescued',(e<=1)&(e0>1)),
                          ('added',(e>1)&(e0<=1)),('near',e<.05),('better',e<e0)]:
            diag[key+'_'+code]=count
        metrics['error_'+code]=e
        metrics['pixel_'+code]=v
    diag['best_one']=np.minimum(v0,v1)<=1
    metrics['best_px']=np.minimum(v0,v1)
    rows=stats(k,p,gr,diag,metrics)
    return rows

def compute(k,paths,locks,run,r):
    base,photo,_=paths
    ref=r.reference(base,k[0],locks[0])
    a=r.pair_data(k,paths,locks,ref)
    m=a['all']
    g=domains(r,a,k)
    gr={name:v for name,v in g.items() if name in ('all','fine','mid','gross','rescued','both','big')
        or (name.startswith('blob_') and 'inside' not in name)}
    data=extract(r,k,run)
    expect=np.isfinite(a['disp'])
    need(np.array_equal(expect,data.pop('mask')),'support')
    known=m[expect]
    matched={name:v[known] for name,v in data.items()}
    need(np.array_equal(matched['d'][:,0],a['disp'][m]),'disparity')
    t,dref=(r.crop(v)[m] for v in ref[1:])
    info=locks[1][k]
    with r.archive(base/'run/inputs'/(k+'.npz'),info['input_sha256']) as inp:
        fb=float(inp['K'][0,0])*float(inp['baseline_m'])
    z0,zp=t+a['ez'][m],t+a['ep'][m]
    rows=[]
    for j,p in enumerate(POOLS,1):
        d=matched['d'][:,j]
        z1=fb/np.maximum(d,1.) if p=='T' else zp
        if p=='P':
            alt=d>0
            need(np.allclose(zp[alt]*d[alt],fb,rtol=2e-7,atol=0),'E049 photo')
        for row in scoring(k,p,matched,t,z0,z1,dref,gr):
            row.update(unrated=0,unrated_h=0,unrated_alt=0,unrated_g=0)
            if row['layer']=='all':
                moves,diag=compare(data['state'][:,[0,j]],data['evidence'][:,j-1])
                row.update(unrated=int((~known).sum()),unrated_h=int((~known&moves['H']).sum()),
                           unrated_alt=int((~known&diag['available']).sum()),
                           unrated_g=int((~known&moves['G']).sum()))
            rows.append(row)
    return rows

def main(base,photo,e49,run,dest):
    need(not dest.exists(),'fresh destination')
    need(signature(run)==load(run/'predictions.json')==load(REC/'E057/predictions.json'),'lock')
    r=imports()
    locks=r.locks()
    rows=[]
    for k in KEYS:
        rows+=compute(k,(base,photo,e49),locks,run,r)
        print('scored',k,flush=True)
    save(dest,dict(rows=rows))

if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('POLAR_BASE E044_PRED E049_RUN E057_RUN SCORES_NEW')
    main(*map(Path,sys.argv[1:]))
