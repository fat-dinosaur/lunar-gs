"""Rerun E054 comparisons from the common per-pair, per-stratum tables."""
import shutil,sys
from pathlib import Path
from trial51 import HERE,REC,KEYS,load,save,need
from read54 import MODES
from archive50 import manifest,write
from archive49 import read,digest,COUNT
HOME=REC/'E054'
GROUPS=('all','fine','mid','gross','jump','smooth','unknown','f0','f1','f2','f3','f4')
CONTROL=REC.parent/'reviews/R253/strata.csv'
EXTRA=('beyond','lost','gained','damage','benefit','full','constrained','n_shrunk',
       'sum_alpha','sum_gain_img','shape0','shape1','shape2','shape3','shape4')

def total(rows):
    valid=[e for e in rows if e['n']]
    obj=digest(rows)
    for name in EXTRA:
        if all(name in r for r in rows):
            obj[name]=sum(a[name] for a in rows)
    if valid:
        obj['debiased']=sum(a['debiased'] for a in valid)/len(valid)
        obj['pooled_mae']=sum(a['mae']*a['n'] for a in valid)/obj['n']
    return obj

def summarize(rows):
    t={(r['mode'],r['pair'],r['layer']):r for r in rows}
    need(len(t)==len(rows)==len(KEYS)*len(GROUPS)*len(MODES),'count')
    stats={}
    for m in MODES:
        stats[m]={}
        for s in GROUPS:
            group=[t[m,k,s] for k in KEYS]
            for k,a in zip(KEYS,group):
                b=t['raw',k,s]
                need(all(a.get(c)==b.get(c) for c in ('n','orig_gross','orig20')),'population')
                if a['n']:
                    need(a['new_gross']+a['remain_gross']==a['gross'],'gross')
                    need(abs(a['mae']-b['mae']-(a['damage']-a['benefit'])/a['n'])<1.e-10,'delta')
                    if m=='raw':
                        need(sum(a['shape'+str(i)] for i in range(5))==a['n'],'bank choice')
                    if m in ('raw','IP','IQ','AP','AQ','BP','BQ','IL','AL','BL'):
                        need(a['beyond']==0,'budget')
            stats[m][s]=total(group)
        for k in KEYS:
            for i,stages in (('all',GROUPS[1:4]),('all',GROUPS[4:7]),('fine',GROUPS[7:])):
                for c in (*COUNT,'beyond','lost','gained'):
                    need(sum(t[m,k,s].get(c,0) for s in stages)==t[m,k,i].get(c,0),'partition')
    hist=load(REC/'E051/summary.json')['stats']['sgbm']
    for a,b in (('raw','raw'),('IP','PC')):
        for s in GROUPS[:7]:
            x,y=stats[a][s],hist[b][s]
            need(all(x.get(col)==y.get(col) for col in COUNT) and
                 abs(x.get('mae',0)-y.get('mae',0))<1e-11,'previous baseline')
    for a in read(CONTROL):
        if a['field']!='scan_mm' or a['pair']=='pooled':
            continue
        s='f'+str(0 if a['group']=='missing' else a['group'])
        for m,h in (('raw','raw_mae_mm'),('IP','PC_mae_mm')):
            r=t[m,a['pair'],s]
            need(r['n']==a['fine'] and (not r['n'] or abs(r['mae']*1000-a[h])<1.e-6),'R253')
    def judge(m):
        n=stats[m]['all']
        f=stats[m]['fine']
        wins=sum(t[m,k,'fine']['mae']<t['IP',k,'fine']['mae'] for k in KEYS)
        main=dict(fine=f['mae']<=.0142,mixed=stats['AM']['fine']['mae']-f['mae']>=.0015,
                  tail=n['gross']<=stats['raw']['all']['gross']+10,wins=wins>=5,
                  bilateral=stats['BP']['fine']['mae']-f['mae']>=.0004,
                  new=n['new_gross']<=stats['BP']['all']['new_gross'])
        def high(a):
            return stats[a]['f4']['pooled_mae']
        terrain=dict(flat=stats[m]['f1']['pooled_mae']<=.00885,
                    steep=high('raw')-high(m)>=.8*(high('raw')-high('IP')))
        return dict(checks=main,passed=all(main.values()),terrain=terrain,
                    passes_local=all(terrain.values()),wins=wins)
    lost_b=sum(t['AS',k,'f4']['debiased']>t['BS',k,'f4']['debiased'] for k in KEYS)
    gap=stats['IS']['f4']['debiased']-stats['AS']['f4']['debiased']
    lock=load(HOME/'predictions.json')['blocks']
    n=sum(q['n'] for q in lock.values())
    need(len(lock)==36 and all(sum(q['shapes'])==q['n'] and q['max_ess_gap']<1.e-6
                             for q in lock.values()),'equality')
    raw=stats['raw']['all']
    need((raw['n'],raw['lt20'],raw['gross'])==(1420202,780845,60121),'subset')
    return dict(split='development',primary='AS',blocks=len(lock),forecasts=len(lock)*len(MODES),
                surfaces=n,full=sum(b['n']-b['incomplete'] for b in lock.values()),
                before_scan=sum(b['queries'] for b in lock.values()),
                max_ess_gap=max(b['max_ess_gap'] for b in lock.values()),
                shape_comparison=dict(lost_to_B=lost_b,gap_vs_I=gap,passed=lost_b<=3 and gap>=.0004),
                gates={m:judge(m) for m in MODES},stats=stats)

def archive(src,dest):
    rows=load(src)['rows']
    obj=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',obj)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/x for x in ('score54.py','archive54.py','archive50.py')]
    files+=[HERE.parent/'stereo_gs'/x for x in ('score49.py','archive49.py')]
    files+=[REC/'E042/scores.json',REC/'E049/predictions.json',REC/'E051/summary.json',
            REC/'E051/predictions.json',HOME/'predictions.json',CONTROL]
    manifest('E054','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='6bccabbe',implementation='3cd52738',**cfg))

def replay(dest):
    obj=summarize(read(HOME/'trials.csv'))
    need(obj==load(HOME/'summary.json'),'summary differs')
    dest.mkdir(parents=True)
    shutil.copyfile(HOME/'trials.csv',dest/'trials.csv')
    save(dest/'summary.json',obj)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive SCORES_JSON NEW_DIR | replay NEW_DIR')
