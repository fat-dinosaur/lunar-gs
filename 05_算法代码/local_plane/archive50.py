"""Compare all allowed E050 conditions, plus fixed E047 T/G rows."""
from pathlib import Path
import csv,hashlib,json,subprocess,sys
from statistics import mean
from itertools import product
import shutil
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'05_算法代码/local_plane'
RECORDS=ROOT/'06_实验与结果/records'
HOME=RECORDS/'E050'
MODES=[x+y+'7' for x,y in product('PDU','FBC')]+['PC3','PC11','PC7L']
SEEDS=list(range(47001,47013))
EXTERNAL=RECORDS/'E047/trials.csv'
PRIMARY='PC7'

def load(p):
    return json.loads(p.read_text('utf8'))
def save(p,x):
    p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,s):
    if not ok:
        raise ValueError(s)
def read(p):
    with p.open(encoding='utf8',newline='') as f:
        return [{k:(v if k in ('mode','state_sha256','pair','layer','init') else
                 (int(v) if v.isdigit() else float(v))) for k,v in r.items() if v}
                for r in csv.DictReader(f)]
def write(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()

def summarize(rows):
    allrows=rows+[r for r in read(EXTERNAL) if r['mode'] in ('T','G')]
    a={(r['seed'],r['case'],r['mode']):r for r in allrows}
    methods=MODES+['T','G']
    check(len(allrows)==len(a)==len(SEEDS)*6*len(methods),'row count')
    for s,j,m in product(SEEDS,range(6),methods):
        r=a[s,j,m]
        for k in ('start_grid','start_inside','target'):
            check(abs(r[k]-a[s,j,'G'][k])<1e-7,'geometry')
        check(abs(abs(r['center_depth']-r['target'])-r['center_error'])<1.e-10,'center error')
        if m in MODES:
            check(0<=r['after']<=r['before'] and r['skip_contrast']+r['skip_support']<=r['stationary']
                  and 0<=r['declined']<=6400 and r['at_limit']<=r['any_clip'],'diagnostic')
    def single(s,m):
        get=lambda js,k:mean(a[s,j,m][k] for j in js)
        good=(1,4);bad=(0,2,3,5)
        gap=lambda j:a[s,j+2,m]['center_error']-a[s,j,m]['center_error']
        return dict(correct=get(good,'mae_grid'),bias=get(bad,'mae_grid'),inside=get(bad,'mae_inside'),
                    bias_start=get(bad,'start_grid'),outside=get(bad,'mae_outer'),
                    center=get(bad,'center_error'),D_flat=gap(0),D_pit=gap(3))
    per={m:[single(s,m) for s in SEEDS] for m in methods}
    means={m:{k:mean(x[k] for x in vals) for k in vals[0]} for m,vals in per.items()}
    def gate(m):
        y=means[m]
        wins=sum(a['correct']<b['correct'] and a['inside']<b['inside']
                 for a,b in zip(per[m],per['T']))
        d=dict(keep=y['correct']<=.012,repair=y['inside']<=.095,
               directions=max(abs(y['D_pit']),abs(y['D_flat']))<=.01)
        return dict(**d,challenge=all(d.values()),wins=wins,
                    whole=y['bias']<y['bias_start'],joint=wins>=9 and y['bias']<y['bias_start'])
    diagnostics={}
    for m in MODES:
        g=[r for r in rows if r['mode']==m]
        diagnostics[m]={k:sum(r[k] for r in g) for k in
                    ('stationary','declined','skip_support','skip_contrast','any_clip','at_limit')}
        diagnostics[m].update(sites=len(g)*6400,
                              avg_samples=mean(r['samples'] for r in g))
    return dict(split='development',fits=len(rows),primary=PRIMARY,seeds=SEEDS,
                means=means,diagnostics=diagnostics,gates={m:gate(m) for m in methods},per_seed=per)

def manifest(study,kind,code,paths,dest,count,run):
    inputs=code.copy()
    for p in [*paths,*sorted((RECORDS.parent/'protocols').glob(study+'*'))]:
        inputs[p.relative_to(ROOT).as_posix()]=digest(p)
    check(not git('status','--porcelain','--',*inputs),'uncommitted input')
    check(all(digest(ROOT/p)==h for p,h in inputs.items()),'digest mismatch')
    save(dest/'manifest.json',dict(schema=1,id=study,kind=kind,revision=git('rev-parse','HEAD'),
         dirty_inputs=False,inputs=inputs,outputs={p.name:digest(p) for p in sorted(dest.iterdir())},
         rows=count,run=dict(split='development',**run)))
def replay(target):
    s=summarize(read(HOME/'trials.csv'))
    check(s==load(HOME/'summary.json'),'recalculation')
    target.mkdir(parents=True)
    shutil.copyfile(HOME/'trials.csv',target/'trials.csv')
    save(target/'summary.json',s)
def archive(src,dest):
    meta=load(src/'settings.json')
    check(meta['modes']==MODES and meta['seeds']==SEEDS and meta['steps']==10,'metadata')
    rows=[]
    for s in SEEDS:
        for j in range(6):
            b=src/f'{s}_{j}'
            items=load(b/'rows.json')
            check([x['mode'] for x in items]==MODES,'order')
            for r in items:
                check((r['seed'],r['case'])==(s,j),'case')
                check(digest(b/(r['mode']+'.npz'))==r['state_sha256'],'hash')
                rows.append(r)
    s=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',s)
    manifest('E050','simulation',meta.pop('code'),[Path(__file__).resolve(),EXTERNAL],dest,len(rows),
             dict(registration='07da563',implementation='6db50be',**meta))
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive TRAIN_DIR FRESH_DIR | replay FRESH_DIR')
