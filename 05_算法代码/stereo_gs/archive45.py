"""Pure CPU replay of the 16-condition paired learning-switch diagnostic."""
from statistics import mean
from pathlib import Path
import sys, hashlib, subprocess, math, json, csv

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
EX=ROOT/'06_实验与结果'
REC=EX/'records/E045'
REF=EX/'records/E043/trials.csv'
SEEDS=tuple(range(43001,43009))
CODES=tuple(range(16))
ORDER='NR'

def need(v,m):
    if not v:
        raise ValueError(m)

def load(p):
    return json.loads(p.read_text('utf8'))

def write(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,sort_keys=True)+'\n','utf8',newline='\n')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    with p.open('r',encoding='utf8',newline='') as f:
        return [{k:(v if k=='mode' or k.endswith('sha256') else float(v)) for k,v in r.items() if v} for r in csv.DictReader(f)]

def bounds(v):
    return [min(v),max(v)]

def summarize(rows):
    z={(r['seed'],r['case'],r['mode'],r['step']):r for r in read(REF)}
    data={(r['seed'],r['code'],r['case'],r['mode']):r for r in rows}
    keys={(s,a,j,d) for s in SEEDS for a in CODES for j in range(6) for d in ORDER}
    need(set(data)==keys and len(rows)==len(keys),'incomplete grid')
    out={'split':'development','fits':len(rows),'textures':len(SEEDS),'settings':{},'factors':{}}
    diffs=[]
    for (s,c,j,m),r in data.items():
        need(all(math.isfinite(v) for k,v in r.items() if k!='mode'),'non-finite condition')
        if not (int(c)&1):
            need(r['max_ray_px']<4e-5,'moved off ray')
        if not (int(c)&8):
            need(abs(r['mean_opacity']-.68)<2e-6,'opacity drift')
        if r['minimum_weight']<.1:
            need(r['n_grid']<6400,'coverage count')
        ref=z[s,j,m,0]
        need(abs(r['loss_0']-ref['loss'])<2e-7,'unmatched start')
        for p in ('center_',''):
            if p+'depth' in r:
                need(abs(r[p+'error']-abs(r[p+'depth']-ref['target']))<1.e-9,'error mismatch')
        if c==15:
            diffs.append(abs(r['center_error']-z[s,j,m,160]['center_error']))
    out['full_replication_center_mae_m']=mean(diffs)
    out['full_replication_center_max_m']=max(diffs)
    out['min_weight']=min(r['minimum_weight'] for r in rows)
    out['partial_grid_fits']=sum(r['n_grid']<6400 for r in rows)
    out['partial_core_rim_fits']=sum(r['n_core']!=52 or r['n_rim']!=500 for r in rows)

    def get(s,c,j,m,k):
        return data[s,c,j,m].get(k)
    def change(s,c,j,m):
        r=get(s,c,j,m,'error')
        return None if r is None else r-z[s,j,m,0]['error']
    def ok(s,c,j,m):
        q=change(s,c,j,m)
        return q is not None and q<=(.02 if j in (1,4) else -.05)
    def measured(c,j,k):
        pairs=[]
        for s in SEEDS:
            if any(get(s,c,u,m,k) is None for u in (j,j+2) for m in ORDER):
                continue
            pairs.append([get(s,c,j+2,m,k)-get(s,c,j,m,k) for m in ORDER])
        if not pairs:
            return {'n':0}
        f=[n-r for n,r in pairs]
        return dict(n=len(f),D_N=mean(a[0] for a in pairs),D_R=mean(a[1] for a in pairs),F=mean(f),
            flips=sum(n>0>r for n,r in pairs),
            loo=bounds([mean(f[:i]+f[i+1:]) for i in range(len(f))]) if len(f)>1 else None)

    for c in CODES:
        cell={w:{'center':measured(c,j,'center_error'),'read':measured(c,j,'error')}
             for w,j in [('flat',0),('pit',3)]}
        cell['both_strong']=all(cell[k]['center']['flips']>=7 and cell[k]['center']['F']>.05
                                 for k in ('flat','pit'))
        for m in ORDER:
            def avg(k,indices):
                v=[get(s,c,j,m,k) for s in SEEDS for j in indices]
                return mean(v) if None not in v else None
            row=dict(passes=sum(all(ok(s,c,j,m) for j in range(6)) for s in SEEDS),
                     corrections=sum(ok(s,c,j,m) for s in SEEDS for j in (0,2,3,5)),
                     flat_grid_mae=avg('mae_grid',[1]),pit_grid_mae=avg('mae_grid',[4]),
                     bias_grid_mae=avg('mae_grid',[0,2,3,5]),bias_error=avg('error',[0,2,3,5]),
                     bias_center_error=avg('center_error',[0,2,3,5]),
                     correct_center_error=avg('center_error',[1,4]),correct_error=avg('error',[1,4]),
                     read_mse=avg('read_mse',range(6)))
            cell[m]=row
        out['settings'][format(c,'04b')]=cell

    for w in ('flat','pit'):
        f=[out['settings'][format(c,'04b')][w]['center']['F'] for c in CODES]
        tab={}
        for i,bit in zip('ASCX',(8,4,2,1)):
            v=[f[c+bit]-f[c] for c in CODES if not c&bit]
            tab[i]={'mean':mean(v),'range':bounds(v),'positive':sum(x>0 for x in v)}
        tab['AS']=mean(f[c+12]-f[c+4]-f[c+8]+f[c] for c in range(4))
        if f[-1]>.05:
            tab['opacity_off_fraction']=f[7]/f[15]
        out['factors'][w]=tab
    return out

def archive(folder,dest):
    info=load(folder/'settings.json')
    sources=[H/k for k in info['code']]
    need(all(p.parent==H and digest(p)==info['code'][p.name] for p in sources),'source drift')
    need(info['order']=='ASCX' and info['factors']==[[int(d) for d in format(c,'04b')] for c in CODES],
         'factor decoding')
    sources+= [H/'archive45.py',REF,EX/'protocols/E045.json',EX/'protocols/E045_参数交叉.md',
                H.parent/'official_probe/evidence.json']
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sources}
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()
    need(not git('status','--porcelain','--',*hashes),'commit code before export')
    rows=[]
    for s in SEEDS:
        for c in CODES:
            for j in range(6):
                for m in ORDER:
                    row=load(folder/f'{s}-{c}-{j}-{m}.json')
                    need((row['seed'],row['code'],row['case'],row['mode'])==(s,c,j,m),'swapped')
                    rows.append(row)
    summary=summarize(rows)
    dest.mkdir(parents=True)
    with (dest/'trials.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    write(dest/'summary.json',summary)
    write(dest/'manifest.json',dict(schema=1,id='E045',kind='simulation',dirty_inputs=False,
        revision=git('rev-parse','HEAD'),rows=len(rows),inputs=hashes,run=dict(split='development',
            registration='985f835',implementation='5cfbdf0',**info),
        outputs={k:digest(dest/k) for k in ('trials.csv','summary.json')}))

def replay(dest):
    result=summarize(read(REC/'trials.csv'))
    need(result==load(REC/'summary.json'),'mismatch')
    dest.mkdir(parents=True)
    (dest/'trials.csv').write_bytes((REC/'trials.csv').read_bytes())
    write(dest/'summary.json',result)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive TRAIN_DIR FRESH_DIR | replay FRESH_DIR')
