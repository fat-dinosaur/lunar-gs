"""E055 replay from paired counts and scores. Scans are not required."""
import shutil,sys
from pathlib import Path
from trial51 import HERE,REC,KEYS,load,save,need
from read55 import MODES,ORACLES,OLD
from score55 import GROUPS,EXTRA
from archive50 import manifest,write
from archive49 import read,digest,COUNT
HOME=REC/'E055'
CONTROL=REC/'E054/trials.csv'
LIMITED=('raw','IP','IQ','IL','BL','RL','PL','CL','WL','K','H','ML','DL','GL','JL')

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
    stats,rest={},{}
    for m in MODES:
        stats[m],rest[m]={},{}
        for s in GROUPS:
            group=[t[m,k,s] for k in KEYS]
            for k,a in zip(KEYS,group):
                b=t['raw',k,s]
                need(all(a.get(c)==b.get(c) for c in ('n','orig_gross','orig20')),'population')
                need(0<=a['changed']<=a['n'] and b['reach_in']<=b['reach']<=b['n'],'range')
                if a['n']:
                    need(a['new_gross']+a['remain_gross']==a['gross'],'gross')
                    need(abs(a['mae']-b['mae']-(a['damage']-a['benefit'])/a['n'])<1.e-10,'delta')
                    if m in LIMITED:
                        need(a['beyond']==0,'budget')
                    if m in ('N','U','V','F','G','J','IW','IQ','Y','O9','OG','M'):
                        need(t['OA',k,s]['mae']<=a['mae']+1.e-5,'oracle')
            stats[m][s]=total(group)
            rest[m][s]=total([r for r in group if r['pair']!='B_30'])
        for k in KEYS:
            for i,stages in (('all',GROUPS[1:4]),('all',GROUPS[4:7])):
                for c in (*COUNT,*EXTRA[:3],'changed'):
                    need(sum(t[m,k,s].get(c,0) for s in stages)==t[m,k,i].get(c,0),'partition')
            need(t[m,k,'all']['n']>=t[m,k,'flip']['n']==t['raw',k,'all']['switched'],'switch')
            if m=='N':
                a,b=t[m,k,'all'],t[m,k,'flip']
                need(a['changed']==b['changed'],'only switched')
                for c in ('gross','new_gross','lt20'):
                    need(a[c]-b.get(c,0)==t['G',k,'all'][c]-t['G',k,'flip'].get(c,0),'no change')
    for a in read(CONTROL):
        if a['mode'] not in OLD or a['layer'] not in GROUPS:
            continue
        b=t[a['mode'],a['pair'],a['layer']]
        need(all(a.get(c)==b.get(c) for c in (*COUNT,'beyond','mae','debiased')),'E054 baseline')
    raw=stats['raw']['all']
    need((raw['n'],raw['orig20'],raw['gross'],stats['raw']['fine']['n'])==
         (1420202,780845,60121,897069),'denominators')
    def beats(a,b):
        return {m:stats[a][s][m]<stats[b][s][m] for s,m in [('all','gross'),('fine','mae')]}
    def wins(a,b):
        return sum(t[a,k,'fine']['mae']<t[b,k,'fine']['mae'] for k in KEYS)
    n,g=stats['N'],stats['G']
    gates=dict(five_fine=rest['N']['fine']['mae']<rest['G']['fine']['mae'],
               five_gross=rest['N']['all']['gross']<rest['G']['all']['gross'],
               six_fine=n['fine']['mae']<g['fine']['mae'],
               six_gross=n['all']['gross']<g['all']['gross'],
               fine=n['fine']['mae']<=.01495,added=n['all']['new_gross']<=70,
               gross=n['all']['gross']<59500,vs_y_fine=n['fine']['mae']<stats['Y']['fine']['mae'],
               vs_y_all=n['all']['mae']<stats['Y']['all']['mae'],
               vs_y_gross=n['all']['gross']<stats['Y']['all']['gross'])
    j=stats['J']
    two=dict(fine=j['fine']['mae']<=g['fine']['mae']-.00005,wins=wins('J','G')>=4,
             gross=j['all']['new_gross']<=g['all']['new_gross'])
    lock=load(HOME/'predictions.json')['blocks']
    need(len(lock)==36 and sum(q['n'] for q in lock.values())==2854979,'lock')
    return dict(split='development',primary='N',oracle=list(ORACLES),blocks=len(lock),
                gates=gates,passed=all(gates.values()),mutual=two,mutual_passed=all(two.values()),
                wins_over_G={m:wins(m,'G') for m in MODES},
                controls={m:beats(m,'N') for m in ('M','K','G','WL')},
                stats=stats,exclude_B30=rest)

def archive(src,dest):
    rows=load(src)['rows']
    obj=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',obj)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/x for x in ('score55.py','archive55.py','archive50.py')]
    files+=[HERE.parent/'stereo_gs'/x for x in ('score49.py','archive49.py')]
    files+=[REC/'E042/scores.json',REC/'E049/predictions.json',REC/'E051/predictions.json',
            HOME/'predictions.json',CONTROL]
    manifest('E055','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='540e1337',implementation='111dd388',prediction_lock='161f1816',**cfg))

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
