"""Pure Python checkpoint replay and paired contrasts for E043. No torch import."""
from pathlib import Path
from statistics import mean
import csv, hashlib, json, math, subprocess, sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EX=ROOT/'06_实验与结果'
SRC=EX/'records/E043'
OLD=tuple(range(41001,41005))
NEW=tuple(range(43001,43009))
CASES=((0.,-.6),(0.,0.),(0.,.6),(1.2,.6),(1.2,1.2),(1.2,1.8))
MODES=('N','R','N2','M')
STEPS=(0,1,10,40,80,160)
CUT=('center_error','error','mae_grid','mae_inside','mae_buffer','mae_outer')
CORE=('seed','case','mode','step','amp','init','center_depth','depth',
      'target','minimum_weight','reverse_minimum_weight','n_grid','reverse_n_grid',
      'reverse_error','reverse_mae_grid','center_mae_grid','bias_grid_all','bias_outer',
      'loss','mseL_N','mseR_N','mseL_R','mseR_R')
DIAG=tuple(t+'_'+r for t in ('opacity','sx','sy','sz') for r in ('core','rim'))+tuple(
    'within_'+r+'_'+d for r in ('core','rim') for d in ('N','R'))
VJP=tuple(t+'_'+a+b for t in ('g','gz_abs','adam') for a in 'NR' for b in 'NR')
KEYS=CORE+CUT+DIAG+VJP+('trace_sha256','array_sha256')

def load(p):
    return json.loads(p.read_text('utf8'))

def dump(p,x):
    p.write_text(json.dumps(x,sort_keys=True,allow_nan=False,indent=2)+'\n','utf8',newline='\n')

def need(v,why):
    if not v:
        raise ValueError(why)

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def emit(path,rows):
    with path.open('w',encoding='utf8',newline='') as fout:
        w=csv.DictWriter(fout,KEYS,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read(path):
    rows=[]
    with path.open('r',encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            rows.append({k:(v if k=='mode' or k.endswith('sha256') else float(v)) for k,v in r.items() if v})
    return rows

def interval(a):
    others=[mean(a[:j]+a[j+1:]) for j in range(len(a))]
    return [min(others),max(others)]

def analysis(rows):
    table={(r['seed'],r['case'],r['mode'],r['step']):r for r in rows}
    keys={(s,j,m,t) for s in OLD+NEW for j in range(6) for m in MODES for t in (0,1,160)}
    need(len(keys)==len(rows) and set(table)==keys,'missing trial, steps or duplicate')
    ad=[]
    for (s,j,m,t),r in table.items():
        need((r['amp'],r['init'])==CASES[int(j)],'invalid conditions')
        need(all(math.isfinite(v) for v in r.values() if type(v) in (float,int)),'nonfinite')
        need(r['n_grid']==r['reverse_n_grid']==6400 and
             min(r['minimum_weight'],r['reverse_minimum_weight'])>=.1,'missing endpoint: retain for failure review')
        for p in ('center_',''):
            need(abs(abs(r[p+'depth']-r['target'])-r[p+'error'])<1e-10,'measurement mismatch')
        need(abs((812*r['mae_inside']+656*r['mae_buffer']+4932*r['mae_outer'])/6400-r['mae_grid'])<1e-8,'spatial balance')
        if t==1 and m!='M':
            ini=table[s,j,m,0]
            ad.append(abs(r['center_depth']-ini['center_depth']-ini['adam_'+('RR' if m=='R' else 'NN')]))
        if t==0:
            need(all(k in r for k in VJP),'missing fixed-state derivatives')
            need(abs(r['center_depth']-table[s,j,'N',0]['center_depth'])<1e-9,'start mismatch')
        if t==160:
            need(all(len(r[k])==64 for k in ('trace_sha256','array_sha256')),'missing trace digest')
    result={'split':'development','n_rows':len(rows),'n_fits':len(rows)//3,
            'max_adam_diff_m':max(ad),'min_weight':min(r['minimum_weight'] for r in rows)}
    def response(s,j,m,t=160,metric='center_error'):
        return table[s,j,m,t][metric]
    def direction(sets,base,key):
        def D(s,m):
            return response(s,base+2,m,160,key)-response(s,base,m,160,key)
        line={m:[D(s,m) for s in sets] for m in MODES}
        diff=[D(s,'N')-D(s,'R') for s in sets]
        repeat=[abs(D(s,'N')-D(s,'N2')) for s in sets]
        f=sum(D(s,'N')>0>D(s,'R') for s in sets)
        avg={m:mean(line[m]) for m in MODES}
        ok=avg['N']>0>avg['R'] and f>=7 and mean(diff)>.05 and mean(diff)>3*mean(repeat)
        return {'mean':avg,'by_texture':line,'leave_one':{m:interval(a) for m,a in line.items()},
                'delta':mean(diff),'loo_delta':interval(diff),'repeat':mean(repeat),'flips':f,
                'meets_rule':bool(ok) if sets==NEW and key=='center_error' else None}

    for name,ids in [('old',OLD),('new',NEW)]:
        group={'seeds':list(ids)}
        for w,j0 in [('flat',0),('pit',3)]:
            group[w]={key:direction(ids,j0,key) for key in ('center_error','error','reverse_error')}
        both=lambda s,m,j:response(s,j,m,160,'error')-response(s,j,m,0,'error')<=(.02 if j in (1,4) else -.05)
        for m in MODES:
            passing=[s for s in ids if all(both(s,m,j) for j in range(6))]
            a={'pass_count':len(passing),'passing':passing,
               'bias_corrected':sum(both(s,m,j) for s in ids for j in (0,2,3,5)),
               'bias_n':len(ids)*4}
            a['cases']=[{k:mean(response(s,j,m,160,k) for s in ids)
                for k in CUT+('bias_grid_all','mseL_N','mseR_N','opacity_core','within_core_N','within_core_R')}
                        for j in range(6)]
            group[m]=a
        result[name]=group
    result['both_pass']=all(result['new'][w]['center_error']['meets_rule'] for w in ('flat','pit'))
    return result

def build(src,tgt):
    meta=load(src/'settings.json')
    files=[HERE/n for n in meta['code']]
    need(all(p.parent==HERE and digest(p)==meta['code'][p.name] for p in files),'changed code')
    need(meta['batch']=='all' and tuple(tuple(c) for c in meta['cases'])==CASES
         and tuple(meta['modes'])==MODES and tuple(meta['steps'])==STEPS,'settings')
    files.extend([HERE/'archive43.py',HERE.parent/'official_probe/evidence.json',
                  EX/'protocols/E043.json',EX/'protocols/E043_排序.md'])
    paths={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    def run(*a):
        return subprocess.check_output(['git',*a],cwd=ROOT).decode().strip()
    need(not run('status','--porcelain','--',*paths),'uncommitted code')
    rows=[]
    for s in OLD+NEW:
        for j in range(6):
            for m in MODES:
                d=src/f'{s}-{j}-{m}'
                trace=load(d/'trace.json')
                need(tuple(r['step'] for r in trace)==STEPS,'incomplete trajectory')
                for item in trace:
                    need((s,j,m)==tuple(item[k] for k in ('seed','case','mode')),'mislabeled')
                    need(item['n_grid']==6400 and item['reverse_n_grid']==6400,'coverage')
                    if item['step'] in (0,1,160):
                        row={k:item[k] for k in KEYS if k in item}
                        if item['step']==160:
                            row.update(trace_sha256=digest(d/'trace.json'),array_sha256=digest(d/'state.npz'))
                        rows.append(row)
    summary=analysis(rows)
    tgt.mkdir(parents=True)
    emit(tgt/'trials.csv',rows)
    dump(tgt/'summary.json',summary)
    dump(tgt/'manifest.json',dict(schema=1,id='E043',revision=run('rev-parse','HEAD'),
             inputs=paths,kind='simulation',dirty_inputs=False,rows=len(rows),
             outputs={f:digest(tgt/f) for f in ('trials.csv','summary.json')},
             run=dict(split='development',protocol='7c1bd74',training='2a54f04',**meta)))

def replay(tgt):
    summary=analysis(read(SRC/'trials.csv'))
    need(summary==load(SRC/'summary.json'),'release does not reproduce')
    tgt.mkdir(parents=True)
    (tgt/'trials.csv').write_bytes((SRC/'trials.csv').read_bytes())
    dump(tgt/'summary.json',summary)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        build(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive RECORDINGS NEW_DIR | replay NEW_DIR')
