"""Free CPU replay of the released E041 checkpoints and contrast table."""
import csv, json, sys, hashlib, subprocess
from pathlib import Path
from statistics import mean
import math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REC=ROOT/'06_实验与结果/records/E041'
REFS=[HERE/f for f in ('render41.py','scene41.py','trial41.py','score41.py','archive41.py')]+[
    ROOT/'06_实验与结果/protocols/E041_同读出.md',ROOT/'06_实验与结果/protocols/E041.json',
    HERE.parent/'official_probe/evidence.json']
SETS=(41001,41002,41003,41004)
CASES=((0,-.6),(0,0),(0,.6),(0,1.2),(1.2,0),(1.2,.6),(1.2,1.2),(1.2,1.8))
STEPS=(0,1,10,40,80,160)
MODES=('fixed','free')

def need(cond,msg):
    if not cond:
        raise ValueError(msg)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,
                               allow_nan=False)+'\n',encoding='utf8',newline='\n')

def load(path):
    return json.loads(path.read_text('utf8'))

def read_rows(path):
    with path.open(encoding='utf8',newline='') as f:
        result=[]
        for row in csv.DictReader(f):
            out={}
            for k,v in row.items():
                if v=='':
                    continue
                if k=='mode':
                    out[k]=v
                else:
                    x=float(v)
                    need(math.isfinite(x),'non-finite metric')
                    out[k]=x
            result.append(out)
        return result

def summarize(rows):
    keys={(s,a,i,m,t) for s in SETS for a,i in CASES for m in MODES for t in STEPS}
    cache={(r['seed'],r['amp'],r['init'],r['mode'],r['step']):r for r in rows}
    need(set(cache)==keys and len(rows)==len(keys),'Missing or duplicate checkpoint')
    for k,r in cache.items():
        need(abs(r['error']-abs(r['depth']-r['target']))<1e-9,'depth arithmetic')
        need(abs(r['psnr']+10*math.log10(r['mse']))<2e-5,'PSNR float32 tolerance')
        need(r['minimum_weight']>=.1 and r['n_grid']==6400 and r['n_local']==1468
             and r['n_rim']==500 and r['n_core']==52 and r['error']==r['common_error'],
             'observed full coverage changed: retain missing cases, revise descriptive report')
        if k[3]=='fixed':
            need(r['move_xyz']==0,'frozen arm moved')
    stats={'split':'development','textures':len(SETS),'fits':len(rows)//len(STEPS),'rows':len(rows),
           'max_psnr_check_db':max(abs(r['psnr']+10*math.log10(r['mse'])) for r in rows),
           'min_weight':min(r['minimum_weight'] for r in rows)}
    for m in MODES:
        def pair(s,a,i):
            return (cache[s,a,i,m,0],cache[s,a,i,m,160])
        def delta(s,a,i,metric='error'):
            x,y=pair(s,a,i)
            return y[metric]-x[metric]
        def group(s):
            return all(delta(s,a,i) <= (.02 if i==a else -.05)
                       for a,i in CASES if abs(i-a)<.61)
        passes=[s for s in SETS if group(s)]
        both=[(s,a,i) for s in SETS for a,i in CASES if .59<abs(i-a)<.61]
        allcases=[(s,a,i) for s in SETS for a,i in CASES]
        n=len(passes)
        loo=[(n-int(s in passes))/(len(SETS)-1) for s in SETS]
        sm={'passes':n,'passing_seeds':passes,'leave_one_range':[min(loo),max(loo)],
            'bias_corrected':sum(delta(*c)<=-.05 for c in both),'bias_n':len(both),
            'grid_up_depth_down_bias':sum(delta(*c,'mae_grid')>0 and delta(*c)<0 for c in both),
            'grid_up_local_down_bias':sum(delta(*c,'mae_grid')>0 and delta(*c,'mae_local')<0 for c in both),
            'image_mse_decreased':sum(delta(*c,'mse')<0 for c in allcases),
            'same_start_response':mean(pair(s,1.2,.6)[1]['depth']-pair(s,0.,.6)[1]['depth'] for s in SETS),
            'conditions':[]}
        for a,i in CASES:
            case={'amp':a,'init':i}
            for t in (0,160):
                rr=[cache[s,a,i,m,t] for s in SETS]
                case[str(t)]={q:mean(x[q] for x in rr) for q in ('error','depth','target','mae_grid',
                                'mae_local','center_error','center_depth','harmonic_error','psnr','move_z','move_xy')}
            sm['conditions'].append(case)
        stats[m]=sm
    return stats

def archive(src,tgt):
    need(not tgt.exists(),'choose a fresh output')
    info=load(src/'settings.json')
    for f in REFS[:4]:
        need(info['code'][f.name]==digest(f),'changed training script '+f.name)
    rows=[]
    for s in SETS:
        for j,(a,i) in enumerate(CASES):
            for m in MODES:
                rr=load(src/f'{s}-{j}-{m}'/'trace.json')
                need([x['step'] for x in rr]==list(STEPS),'incomplete trajectory')
                need(all((x['amp'],x['init'],x['mode'],x['seed'])==(a,i,m,s) for x in rr),'wrong labels')
                rows.extend(rr)
    summarize(rows)
    tgt.mkdir(parents=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (tgt/'trials.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    save(tgt/'summary.json',summarize(read_rows(tgt/'trials.csv')))
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()
    inputs={f.relative_to(ROOT).as_posix():digest(f) for f in REFS}
    need(not git('status','--porcelain','--',*inputs),'inputs are not committed')
    save(tgt/'manifest.json',dict(id='E041',kind='simulation',schema=1,revision=git('rev-parse','HEAD'),
        dirty_inputs=False,inputs=inputs,rows=len(rows),
        outputs={f:digest(tgt/f) for f in ('trials.csv','summary.json')},
        run=dict(split='development',registration='3243a6e',training='5164049',**info)))

def replay(tgt):
    stats=summarize(read_rows(REC/'trials.csv'))
    need(stats==load(REC/'summary.json'),'summary differs')
    tgt.mkdir(parents=True,exist_ok=False)
    (tgt/'trials.csv').write_bytes((REC/'trials.csv').read_bytes())
    save(tgt/'summary.json',stats)

if __name__=='__main__':
    if sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('replay OUT | archive TRAINING_ROOT OUT')
