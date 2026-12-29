"""E053 audit. The full event sweep needs locally held scored samples."""
from pathlib import Path
import shutil,sys
from trial51 import REC,HERE,KEYS,need,load,save
from switch53 import MODES
from archive50 import manifest,write
from archive49 import read,COUNT,digest
HOME=REC/'E053'
LAYERS=('all','fine','mid','gross','jump','smooth','unknown')
MORE=('selected','moved','down','up','peak_gross','extra_local','gain','loss','lock',
      'pair_gap','win_image','dark_rescue','unseen','left_right','support_only')

def total(rows):
    out=digest(rows)
    out.update({k:sum(a[k] for a in rows) for k in MORE if all(k in a for a in rows)})
    if out['n']:
        out['pooled_mae']=sum(a.get('mae',0)*a['n'] for a in rows)/out['n']
    return out

def summarize(rows):
    diag=load(HOME/'thresholds.json')
    modes=(*MODES,'hindsight') if diag['feasible'] else MODES
    t={(r['mode'],r['pair'],r['layer']):r for r in rows}
    need(len(t)==len(rows)==len(KEYS)*len(modes)*len(LAYERS),'population')
    stats={}
    for m in modes:
        stats[m]={}
        for s in LAYERS:
            group=[t[m,k,s] for k in KEYS]
            for k,a in zip(KEYS,group):
                b=t['raw',k,s]
                need(all(a.get(c)==b.get(c) for c in ('n','orig_gross','orig20')),'same reference')
                if a['n']:
                    need(abs(a['mae']-b['mae']-(a['loss']-a['gain'])/a['n'])<1.e-10,'movement')
                    need(a['new_gross']+a['remain_gross']==a['gross'],'transitions')
                    need(0<=a['moved']<=a['n'] and 0<=a['selected']<=a['n'],'counts')
            stats[m][s]=total(group)
        for k in KEYS:
            for p in (1,4):
                for c in (*COUNT,'moved','selected','up','down','peak_gross'):
                    need(sum(t[m,k,s].get(c,0) for s in LAYERS[p:p+3])==t[m,k,'all'][c],'partition')
        if m in ('N','C','NA','CA'):
            for s in LAYERS:
                a,b=stats[m][s],stats[m[0]+'0'][s]
                need(a['selected']==b['selected'] and a['peak_gross']==b.get('gross',0),'same peaks')
    raw=stats['raw']['all']
    need((raw['n'],raw['gross'],raw['lt20'])==(1420202,60121,780845),'E049')
    need(stats['photo']['all']['gross']==18762 and stats['A']['all']['gross']==60180,'E051')
    for m in ('raw','A','photo'):
        history=load(REC/'E051/summary.json')['stats']
        match=history['photo' if m=='photo' else 'sgbm']['PC' if m=='A' else 'raw']
        for s in LAYERS:
            a,b=stats[m][s],match[s]
            need(a['n']==b['n'] and abs(a.get('mae',0)-b.get('mae',0))<1.e-10,'E051 replay')
    if diag['feasible']:
        a=stats['hindsight']
        need(abs(a['fine']['mae']-diag['fine'])<1.e-10 and a['all']['gross']==diag['gross']
             and a['all']['selected']==diag['selected'],'best cut')
    def gate(m):
        a=stats[m]['all']
        f=stats[m]['fine']['mae']
        wins={s:sum(t[m,k,s]['mae']<t['raw',k,s]['mae'] for k in KEYS) for s in ('all','fine')}
        n=dict(gross=a['gross']<=26000,overall=a['mae']<=.165,fine=f<=.0156,
               beats_cut=bool(diag['feasible']) and f<=diag['fine']-.003,retained=a['keep20']>=760000,
               new=a['new_gross']<=1500,within=a['lt20']>=830000,tail=a['extra_local']<=10)
        c=dict(gross=a['gross']<=35000,fine=f<=.0165,overall=a['mae']<=.200,
               retained=a['keep20']>=755000,consistent=wins['all']>=5)
        return dict(wins=wins,gross_change=a['gross']-raw['gross'],N=n,C=c,
                    passes_N=all(n.values()),passes_C=all(c.values()))
    lock=load(HOME/'predictions.json')['blocks']
    need(len(lock)==36 and all(set(b['counts'])==set(MODES) for b in lock.values()),'lock')
    return dict(split='development',primary=['N','C'],blocks=len(lock),forecasts=len(lock)*len(MODES),
                before_scan=sum(v['n'] for v in lock.values()),diagnostic=diag,
                gates={m:gate(m) for m in modes},stats=stats)

def archive(src,dest):
    item=load(src)
    rows=item['rows']
    need(item['diagnostic']==load(HOME/'thresholds.json'),'sweep')
    obj=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',obj)
    cfg=load(HOME/'predictions.json')['settings']
    add=[HERE/x for x in ('score53.py','archive53.py','check_sweep53.py','archive50.py')]
    add+=[HERE.parent/'stereo_gs'/x for x in ('score49.py','archive49.py')]
    add+=[REC/'E042/scores.json',REC/'E049/predictions.json',REC/'E051/summary.json',
          REC/'E051/predictions.json',HOME/'predictions.json',HOME/'thresholds.json']
    manifest('E053','observation',cfg.pop('code'),add,dest,len(rows),
             dict(registration='576458af',implementation='0b9eb0ec',freeze='fd506a5e',**cfg))

def replay(dest):
    obj=summarize(read(HOME/'trials.csv'))
    need(obj==load(HOME/'summary.json'),'replay')
    dest.mkdir(parents=True)
    shutil.copyfile(HOME/'trials.csv',dest/'trials.csv')
    save(dest/'summary.json',obj)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='replay':
        replay(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='archive':
        archive(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('archive SCORES NEW_DIR | replay NEW_DIR')
