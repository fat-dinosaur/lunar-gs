"""Development-only pairing across all E047 arms; stdlib CSV replay."""
import csv, json, subprocess, sys, hashlib, math
from statistics import mean
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
EX=ROOT/'06_实验与结果'
HERE=EX/'records/E047'
MODES='GNMABPST'
SEEDS=tuple(range(47001,47013))
CASES=range(6)

def load(f):
    return json.loads(f.read_text('utf8'))

def save(f,x):
    f.write_text(json.dumps(x,allow_nan=False,sort_keys=True,indent=1)+'\n','utf8',newline='\n')

def check(x,msg):
    if not x:
        raise ValueError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    with p.open(encoding='utf8',newline='') as f:
        return [{k:v if k=='mode' else float(v) for k,v in r.items() if v} for r in csv.DictReader(f)]

def summarize(rows):
    table={(r['seed'],r['case'],r['mode']):r for r in rows}
    keys={(s,j,m) for s in SEEDS for j in CASES for m in MODES}
    check(set(table)==keys and len(rows)==len(keys),'missing or duplicate condition')
    for (s,j,m),r in table.items():
        check(all(math.isfinite(v) for k,v in r.items() if k!='mode'),'nonfinite')
        init=table[s,j,'G']
        for k in ('start_grid','start_inside','target'):
            check(init[k]==r[k],'different initial geometry')
        check(abs(abs(r['center_depth']-r['target'])-r['center_error'])<1e-8,'center')
        if m not in ('N','T'):
            check(abs(init['initial_loss']-r['initial_loss'])<1e-8,'appearance changed before start')
        if m!='T':
            check('read_minimum_weight' in r,'missing coverage')
    def calc(mode,seed):
        def values(js,k):
            v=[table[seed,j,mode].get(k) for j in js]
            return mean(v) if None not in v else None
        bias=(0,2,3,5)
        good=(1,4)
        result=dict(correct=values(good,'mae_grid'),bias=values(bias,'mae_grid'),
                    inside=values(bias,'mae_inside'),unmoved_steps=values(CASES,'zero_step_rate'),
                    travel=values(CASES,'move_sum'),avg_net_px=values(CASES,'net_abs'),
                    start_correct=values(good,'start_grid'),start_bias=values(bias,'start_grid'),
                    start_inside=values(bias,'start_inside'),outside=values(bias,'mae_outer'),
                    correct_center=values(good,'center_error'),bias_center=values(bias,'center_error'))
        for title,j in [('flat',0),('pit',3)]:
            result['D_'+title]=table[seed,j+2,mode]['center_error']-table[seed,j,mode]['center_error']
        if mode!='T':
            for name,t in [('correct',good),('bias',bias)]:
                result[name+'_read_error']=values(t,'read_error')
                result[name+'_read_grid']=values(t,'read_mae_grid')
        return result
    shots={m:[calc(m,s) for s in SEEDS] for m in MODES}
    def avg(v):
        return None if None in v else mean(v)
    details={m:{k:avg([x[k] for x in shot]) for k in shot[0]} for m,shot in shots.items()}
    effects={}
    for m in MODES[1:]:
        gain=[{key:x[key]-g[key] for key in ('correct','inside','bias')}
              for x,g in zip(shots[m],shots['G'])]
        p={k:mean(t[k] for t in gain) for k in gain[0]}
        wins=sum(x['correct']>0 and x['inside']>0 for x in gain)
        effects[m]={'means':p,'pairs':gain,'joint_wins':wins,
          'gate':p['correct']>=.002 and p['inside']>=.005 and p['bias']>=0 and wins>=9}
    gap={m:max(table[s,j,m]['budget_gap'] for s in SEEDS for j in CASES) for m in 'BPS'}
    ratios={m:mean(table[s,j,m]['movement_fraction'] for s in SEEDS for j in CASES) for m in 'BPS'}
    terms=[r for r in rows if r['mode']!='T']
    return dict(split='development',fits=len(rows),seeds=list(SEEDS),
        means=details,gain=effects,max_gap=gap,mean_budget_ratio=ratios,
        meets=effects['B']['gate'] and effects['M']['gate'] and gap['B']<=.0001,
        min_weight=min(r['read_minimum_weight'] for r in terms),
        incomplete=sum(r['read_n_grid']<6400 for r in terms))

def archive(src,out):
    meta=load(src/'settings.json')
    check(meta['methods']==list(MODES) and meta['seeds']==list(SEEDS)
            and meta['steps']==160,'metadata')
    inputs=meta['code'].copy()
    for f in (Path(__file__).resolve(),EX/'protocols/E047.json',EX/'protocols/E047_梯度.md',
              EX/'protocols/E047_配平补记.md',ROOT/'05_算法代码/official_probe/evidence.json'):
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()
    check(not git('status','--porcelain','--',*inputs),'inputs uncommitted')
    check(all(sha(ROOT/k)==sig for k,sig in inputs.items()),'changed code')
    state_hash=hashlib.sha256()
    rows=[]
    for s in SEEDS:
        for j in CASES:
            f=src/f'{s}_{j}'
            lines=load(f/'rows.json')
            check([r['mode'] for r in lines]==list(MODES),'missing arm')
            for row in lines:
                check(row['seed']==s and row['case']==j,'wrong condition')
                state_hash.update(bytes.fromhex(sha(f/(row['mode']+'.npz'))))
                rows.append(row)
    stats=summarize(rows)
    out.mkdir(parents=True)
    with (out/'trials.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    save(out/'summary.json',stats)
    save(out/'manifest.json',dict(schema=1,id='E047',kind='simulation',dirty_inputs=False,
        revision=git('rev-parse','HEAD'),rows=len(rows),inputs=inputs,run=dict(split='development',
          registration='bb88da7',implementation='f625a2a',state_digests_sha256=state_hash.hexdigest(),**meta),
        outputs={k:sha(out/k) for k in ('trials.csv','summary.json')}))

def replay(dest):
    result=summarize(read(HERE/'trials.csv'))
    check(result==load(HERE/'summary.json'),'mismatch')
    dest.mkdir(parents=True)
    (dest/'trials.csv').write_bytes((HERE/'trials.csv').read_bytes())
    save(dest/'summary.json',result)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive TRAIN_DIR FRESH_DIR | replay FRESH_DIR')
