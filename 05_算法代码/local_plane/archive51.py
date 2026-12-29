"""Fair E051 replay: labels, pair weights and fallback counts are explicit."""
from pathlib import Path
import shutil,sys
from statistics import mean
from trial51 import HERE,REC,INIT,KEYS,METHODS
from archive50 import load,save,check,read,write,manifest
from archive49 import STRATA,COUNT,digest
PREVIOUS=REC/'E049/trials.csv'
HOME=REC/'E051'
PRIOR=('raw','T','N','M','G','oracle')
LAYERS=STRATA
MAIN='PC'

def summarize(rows):
    old=[r for r in read(PREVIOUS) if r['view']=='center' and r['mode'] in PRIOR]
    full=rows+old
    t={(r['init'],r['mode'],r['pair'],r['layer']):r for r in full}
    check(len(t)==len(full)==len(INIT)*(len(METHODS)+len(PRIOR))*len(KEYS)*len(LAYERS),'count')
    stats={}
    for i in INIT:
        stats[i]={}
        for m in (*METHODS,*PRIOR):
            for k in KEYS:
                q={s:t[i,m,k,s] for s in LAYERS}
                for s,row in q.items():
                    raw=t[i,'raw',k,s]
                    for field in ('n','orig20','orig_gross'):
                        check(raw.get(field)==row.get(field),'different population')
                    if m in METHODS:
                        check(0<=row['skip']<=row['stationary']<=row['n'],'skip')
                    if row['n']:
                        check(row['gross']==row['remain_gross']+row['new_gross'],'transition')
                        check(0<=row['keep20']<=row['orig20'] and row['lt20']>=row['keep20'],'20 mm')
                        check(row['mae']>=t[i,'oracle',k,s]['mae']-.0001,'lower envelope')
                for n in (1,4,7):
                    sub=[q[p] for p in LAYERS[n:n+3]]
                    for metric in COUNT:
                        check(sum(r.get(metric,0) for r in sub)==q['all'][metric],'partition')
                    check(abs(sum(r['n']*r.get('mae',0.) for r in sub)/q['all']['n']-
                              q['all']['mae'])<1.e-10,'mae')
            stats[i][m]={}
            for s in LAYERS:
                pool=[t[i,m,k,s] for k in KEYS]
                z=digest(pool)
                if z['n']:
                    z['pooled_mae']=sum(a.get('mae',0.)*a['n'] for a in pool)/z['n']
                if m in METHODS:
                    for f in ('skip','stationary','limit'):
                        z[f]=sum(a[f] for a in pool)
                stats[i][m][s]=z
    def compare(i,m,b):
        delta={s:[t[i,b,k,s]['mae']-t[i,m,k,s]['mae'] for k in KEYS] for s in ('all','fine')}
        net=stats[i][m]['all']['gross']-stats[i][b]['all']['gross']
        n=sum(a>0 and f>0 for a,f in zip(delta['all'],delta['fine']))
        return dict(gains_m=delta,fine_wins=sum(x>0 for x in delta['fine']),joint_wins=n,
                    gross_change=net,passed=n>=4 and net<=0 and all(mean(v)>0 for v in delta.values()))
    comparisons={i:{m:{o:compare(i,m,o) for o in PRIOR[:-1]} for m in METHODS} for i in INIT}
    goals={}
    for m in METHODS:
        a=stats['sgbm'][m]
        ok=dict(fine=a['fine']['mae']<=.0135,at_least_five=comparisons['sgbm'][m]['raw']['fine_wins']>=5,
                count20=a['all']['lt20']>780845,gross=a['all']['gross']<=60121)
        goals[m]={**ok,'passed':all(ok.values())}
    old=stats['sgbm']['raw']['all']
    check((old['n'],old['lt20'],old['gross'])==(1420202,780845,60121),'E049')
    return dict(split='development',methods=list(METHODS),primary=MAIN,forecasts=432,
                pairs=list(KEYS),stats=stats,comparisons=comparisons,goals=goals)

def archive(src,dest):
    scored=load(src)
    rows=scored['rows']
    s=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',s)
    meta=load(HOME/'predictions.json')['settings']
    add=[HERE/'score51.py',HERE/'archive50.py',HERE/'archive51.py',PREVIOUS,
         HERE.parent/'stereo_gs/score49.py',HERE.parent/'stereo_gs/archive49.py',
         REC/'E042/scores.json',REC/'E044/predictions.json',REC/'E049/predictions.json',
         HOME/'predictions.json']
    manifest('E051','observation',meta.pop('code'),add,dest,len(rows),
             dict(registration='cd4163b',implementation='86a1a65',freeze='9189848',**meta))

def replay(dest):
    s=summarize(read(HOME/'trials.csv'))
    check(s==load(HOME/'summary.json'),'replay')
    dest.mkdir(parents=True)
    shutil.copyfile(HOME/'trials.csv',dest/'trials.csv')
    save(dest/'summary.json',s)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive SCORES_JSON FRESH_DIR | replay FRESH_DIR')
