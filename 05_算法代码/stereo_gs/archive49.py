"""E049 numeric archive. Public replay recomputes summaries from per-pair tables."""
from pathlib import Path
import csv, math, shutil, subprocess, sys
from lock49 import sha, load, need, save, REC, ROOT, KEYS, INIT, TOPS, ARMS
from score49 import CENTERS, RENDER, STRATA

HERE=REC/'E049'
FILES=('trials','coverage','traces')
COUNT=('n','d_gt1','d_gt2','lt100','lt20','gross','new_gross','orig_gross',
       'remain_gross','orig20','keep20','e042_keep20')
FLOAT=('mae','median','p95','bias','d_mae','change_abs','center_minus_raw','read_minus_center','mixing_abs')

def mean(x):
    a=list(x)
    need(a and all(math.isfinite(v) for v in a),'nonfinite')
    return math.fsum(a)/len(a)

def read(p):
    def parse(s):
        if s in ('',None):
            return None
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s
    with p.open(encoding='utf8',newline='') as f:
        return [{k:parse(v) for k,v in r.items() if v} for r in csv.DictReader(f)]

def digest(lines):
    rows=[r for r in lines if r['n']]
    d=dict(pairs=len(rows),n=sum(r['n'] for r in rows))
    if rows:
        d.update({m:sum(r[m] for r in rows) for m in COUNT[1:]})
        d.update({m:mean(r[m] for r in rows) for m in FLOAT})
    return d

def summarize(tables):
    trials,cov,trace=(tables[k] for k in FILES)
    def index(rows,cols):
        a={tuple(r[k] for k in cols):r for r in rows}
        need(len(a)==len(rows),'duplicated key')
        return a
    t=index(trials,('init','view','mode','layer','pair'))
    c=index(cov,('init','pair'))
    f=index(trace,('init','mode','pair','y'))
    need(len(t)==len(INIT)*len(KEYS)*(len(CENTERS)+len(RENDER))*len(STRATA)
         and len(c)==12 and len(f)==288,'missing samples')
    means={}
    totals={}
    fits={}
    for i in INIT:
        for key in KEYS:
            info=c[i,key]
            need(0<info['intersect']<=info['fixed']<=info['q'],'coverage')
            for m in RENDER[1:]:
                x=info[m+'_on_initial']
                y=info[m+'_on_q']
                need(info['intersect']<=x<=info['fixed'] and x<=y<=info['q'],'readout')
            need(info['fixed']==c['sgbm',key]['fixed'],'different support')
        totals[i]={j:sum(c[i,k][j] for k in KEYS) for j in c[i,KEYS[0]]
                   if j not in ('pair','init','fb')}
        means[i]={}
        for view,methods in (('center',CENTERS),('read',RENDER)):
            means[i][view]={}
            for m in methods:
                for key in KEYS:
                    rr={s:t[i,view,m,s,key] for s in STRATA}
                    n=c[i,key]['fixed' if view=='center' else 'intersect']
                    need(rr['all']['n']==n and rr['fine']['n']>0,'domain')
                    for g in (1,4,7):
                        sub=[rr[j] for j in STRATA[g:g+3]]
                        need(sum(r['n'] for r in sub)==n,'partition n')
                        need(abs(sum(r.get('mae',0)*r['n'] for r in sub)/n-rr['all']['mae'])<1.e-10,
                             'partition errors')
                        for p in COUNT[1:]:
                            need(sum(r.get(p,0) for r in sub)==rr['all'][p],'partition '+p)
                    for layer,r in rr.items():
                        need(r['n']==t[i,view,'raw',layer,key]['n'],'support')
                        if r['n']:
                            need(r['gross']==r['new_gross']+r['remain_gross'] and
                                 0<=r['keep20']<=r['orig20']<=r['n'],'transitions')
                            delta=r['bias']-t[i,view,'raw',layer,key]['bias']
                            need(abs(delta-r['center_minus_raw']-r['read_minus_center'])<1.e-10,
                                 'signed decomposition')
                means[i][view][m]={s:digest([t[i,view,m,s,k] for k in KEYS]) for s in STRATA}
        fits[i]={}
        for m in ARMS:
            seq=[f[i,m,k,y] for k in KEYS for y in TOPS]
            need(all(0<=a['max_shift']<.801 for a in seq),'position update')
            fits[i][m]=dict(improved=sum(a['last']<a['first'] for a in seq),
                            **{l:mean(a[l] for a in seq) for l in ('first','last','normal','shift')})
    def pair(i,m,o):
        v=means[i]['center']
        gains={s:v[o][s]['mae']-v[m][s]['mae'] for s in ('all','fine')}
        joint=sum(all(t[i,'center',m,s,k]['mae']<t[i,'center',o,s,k]['mae']
                      for s in ('all','fine')) for k in KEYS)
        more=v[m]['all']['gross']-v[o]['all']['gross']
        return dict(gains_m=gains,joint=joint,extra_gross=more,
                    passes=min(gains.values())>0 and joint>=4 and more<=0)
    comparisons={i:{m:{other:pair(i,m,other)
                       for other in (('raw','T','N','M') if m=='G' else ('raw','T'))}
                    for m in ('N','M','G')} for i in INIT}
    keeps={i:all(q['passes'] for q in comparisons[i]['G'].values()) for i in INIT}
    best=[m for m in ('N','M','G') if all(comparisons[i][m][o]['passes']
                                            for i in INIT for o in ('raw','T'))]
    return dict(split='development',fits=len(trace),measurements=totals['sgbm']['fixed'],
                means=means,coverage=totals,photometric=fits,comparisons=comparisons,
                consensus=keeps,both_vs_raw_and_T=best)

def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()

def archive(local,dest):
    scores=load(local)
    pred=load(HERE/'predictions.json')
    inputs=pred['settings']['code'].copy()
    for p in [Path(__file__).resolve().parent/k for k in ('lock49.py','score49.py','archive49.py')]+[
                 HERE/'predictions.json',REC/'E044/predictions.json',REC/'E042/scores.json',
                 ROOT/'05_算法代码/official_probe/evidence.json',
                 *sorted((REC.parent/'protocols').glob('E049*'))]:
        inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    need(not git('status','--porcelain','--',*inputs),'uncommitted inputs')
    need(all(sha(ROOT/k)==v for k,v in inputs.items()),'changed inputs')
    s=summarize(scores)
    dest.mkdir(parents=True)
    for name in FILES:
        rows=scores[name]
        with (dest/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    save(dest/'summary.json',s)
    manifest=dict(schema=1,id='E049',kind='observation',dirty_inputs=False,inputs=inputs,
                  revision=git('rev-parse','HEAD'),rows=len(scores['trials']),
                  run=dict(split='development',registration='148465c',training='47ec6de',
                           freeze='222b8f7',numpy=scores['numpy'],reference='POLAR T11 E042 Q',
                           steps=80,strip_height=96,inner_rows=[16,80]),
                  outputs={p.name:sha(p) for p in sorted(dest.iterdir())})
    save(dest/'manifest.json',manifest)

def replay(dest):
    out=summarize({k:read(HERE/(k+'.csv')) for k in FILES})
    need(out==load(HERE/'summary.json'),'summary mismatch')
    dest.mkdir(parents=True)
    for k in FILES:
        shutil.copyfile(HERE/(k+'.csv'),dest/(k+'.csv'))
    save(dest/'summary.json',out)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive LOCAL_RESULT FRESH_DIR | replay FRESH_DIR')
