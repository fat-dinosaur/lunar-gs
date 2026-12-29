"""E052 comparisons. No training modules beyond names are executed on replay."""
from pathlib import Path
import sys,shutil
from trial52 import MODES
from trial51 import REC,KEYS,HERE
from archive50 import load,save,check,write,manifest
from archive49 import STRATA,COUNT,digest,read
HOME=REC/'E052'
PREVIOUS=REC/'E051/trials.csv'
INITIAL=REC/'E049/trials.csv'

def aggregate(rows):
    data=digest(rows)
    for k in ('moved','sum_step','worse','sum_extra','absolute_damage','absolute_gain',
              'eligible','covered','covered_moved','worse_exact','violation','limited'):
        if all(k in r for r in rows):
            data[k]=sum(r[k] for r in rows)
    if data['n']:
        data['pooled_mae']=sum(a.get('mae',0)*a['n'] for a in rows)/data['n']
    return data

def summarize(rows):
    old=[r for r in read(INITIAL) if r['view']=='center' and r['init']=='sgbm' and r['mode']=='raw']
    pc=[r for r in read(PREVIOUS) if r['init']=='sgbm' and r['mode']=='PC']
    methods=(*MODES,'raw','PC')
    t={(r['mode'],r['pair'],r['layer']):r for r in rows+old+pc}
    check(len(t)==len(rows+old+pc)==len(KEYS)*len(methods)*len(STRATA),'population')
    stats={}
    for m in methods:
        stats[m]={}
        for s in STRATA:
            group=[t[m,k,s] for k in KEYS]
            for k,a in zip(KEYS,group):
                b=t['raw',k,s]
                for c in ('n','orig_gross','orig20'):
                    check(a.get(c)==b.get(c),'support')
                if not a['n'] or m not in MODES:
                    continue
                check(abs(a['mae']-b['mae']-(a['absolute_damage']-a['absolute_gain'])/a['n'])
                      <1.e-10,'paired errors')
                check(0<=a['worse']<=a['moved']<=a['n'],'changes')
                check(a['new_gross']+a['remain_gross']==a['gross'],'gross')
                if m=='K':
                    check(a['moved']==0 and abs(a['mae']-b['mae'])<1e-12,'fixed comparator')
                if m in 'SUV':
                    check(0<=a['covered_moved']<=a['covered']<=a['eligible']<=a['n'] and
                          a['covered_moved']<=a['moved']<=a['eligible'] and a['violation']==0
                          and a['worse_exact']<=a['moved']-a['covered_moved'],'conditional')
            stats[m][s]=aggregate(group)
        for k in KEYS:
            for p in (1,4,7):
                for c in COUNT:
                    check(sum(t[m,k,s].get(c,0) for s in STRATA[p:p+3])==t[m,k,'all'][c],'partition')
    raw=stats['raw']
    check((raw['all']['n'],raw['all']['lt20'],raw['all']['gross'])==(1420202,780845,60121),'E049')
    def gate(m):
        r=stats[m]['all']
        wins={s:sum(t[m,k,s]['mae']<t['raw',k,s]['mae'] for k in KEYS) for s in ('all','fine')}
        goals=dict(retain=r['keep20']>=765000,new=r['new_gross']<20,
                   enough_net=r['lt20']>=800845,all=r['mae']<=raw['all']['mae'],
                   fine=stats[m]['fine']['mae']<=.01548,consistent=wins['fine']>=5)
        return dict(checks=goals,wins=wins,net20=r['lt20']-780845,passed=all(goals.values()),
                    E051=stats[m]['fine']['mae']<=.0135 and wins['fine']>=5 and
                    r['lt20']>780845 and r['gross']<=60121)
    lock=load(HOME/'predictions.json')['blocks']
    check(len(lock)==36 and all(d['count']['R']==d['count']['S'] for d in lock.values()),'random count')
    return dict(split='development',primary='S',forecasts=len(MODES)*len(lock),
                before_scan_count=sum(d['n'] for d in lock.values()),
                matched_before_scan=sum(d['count']['S'] for d in lock.values()),
                gates={m:gate(m) for m in (*MODES,'PC')},stats=stats)

def archive(src,dest):
    rows=load(src)['rows']
    s=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',s)
    meta=load(HOME/'predictions.json')['settings']
    add=[HERE/'score52.py',HERE/'archive50.py',HERE/'archive52.py',PREVIOUS,INITIAL,
         HERE.parent/'stereo_gs/score49.py',HERE.parent/'stereo_gs/archive49.py',
         REC/'E042/scores.json',REC/'E049/predictions.json',HOME/'predictions.json']
    manifest('E052','observation',meta.pop('code'),add,dest,len(rows),
             dict(registration='f8ae539b',implementation='c283c79b',**meta))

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
