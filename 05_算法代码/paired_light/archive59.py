"""Checks for E059's directional accounting and the non-duplicated centre union."""
from pathlib import Path
import sys
import shutil
from score59 import AREAS,AXES,ALL,HOME,REC,STATIONS,DIRECTIONS,LIGHT,need,load,save
from trial59 import HERE,KEYS
from archive50 import manifest,write
from archive49 import read
REV=REC.parent/'reviews'
NAMES=['q','n','both','only30','only270','none','n_f','n_g','at64','limit65','deep',
       'other_fine','other_mid','other_bad','other_missing','gross','fine','keep_bad',
       'gross_fine','new_bad','fine_bad','fine_lost','changed','back']

def validate(rows):
    t={(r['pair'],r['area'],r['method']):r for r in rows}
    need(len(rows)==len(t)==9*len(AREAS)*len(ALL),'records')
    old={(r['pair'],r['layer']):r for r in read(REC/'E051/trials.csv')
         if r['mode']=='PC' and r['init']=='sgbm'}
    for (k,a,m),r in t.items():
        station,source=k.split('_')
        need(station in list(STATIONS) and source in (*LIGHT,'U') and m in ALL and a in AREAS,'key')
        need(all(isinstance(r[x],int) and 0<=r[x]<=r['q'] for x in NAMES),'nonnegative counts')
        need(r['q']==r['none']+r['both']+r['only30']+r['only270'],'joint availability')
        need(r['n']==r['both']+sum(r['only'+j] for j in LIGHT if source in ('U',j)),'union')
        need(r['gross']==r['keep_bad']+r['new_bad'] and
             r['fine_bad']<=r['new_bad'] and r['fine_bad']<=r['fine_lost']<=r['n_f'] and
             r['gross_fine']+r['keep_bad']<=r['n_g'],'crossing')
        need(r['at64']<=r['limit65']<=r['n_g'] and r['deep']<=r['n_g'],'lower edge')
        need(sum(r['other_'+x] for x in ('fine','mid','bad','missing'))==r['n_g'],'partition')
        need(all(r[x]==t[k,a,'raw'][x] for x in NAMES[:15]),'base')
        if m=='raw':
            need(r['fine']==r['n_f'] and r['gross']==r['n_g'] and r['changed']==0,'original')
        if m=='best':
            need(r['gross']==r['other_bad']+r['other_missing'] and not r['new_bad'],'oracle')
        if source!='U':
            need(all(r[x+'_n']==t[k,a,'raw'][x+'_n'] and 0<r[x+'_n']<=r['n_f']
                     and r[x+'_mm']>=0 for x in AXES),'gap support')
            if a=='full':
                need(r['n']==old[k,'all']['n'] and r['n_g']==old[k,'all']['orig_gross']
                     and r['n_f']==old[k,'fine']['n'],'E051 support')
                if m=='pc':
                    need(abs(r['mae_f_mm']-1000*old[k,'fine']['mae'])<1.e-4,'PC7')
        if source=='U':
            lo,hi=[t[station+'_'+j,a,m] for j in LIGHT]
            need(lo['n']+hi['n']==r['n']+r['both'],'same address')
            need(lo['other_bad']==hi['other_bad']==r['other_bad'],'bad intersection')
            if m not in ('raw','pc'):
                need(max(lo['gross'],hi['gross'])<=r['gross']<=lo['gross']+hi['gross'],'gross union')
            if m=='best':
                need(r['gross']==r['other_bad']+lo['other_missing']+hi['other_missing'],'union oracle')
        need(t[k,'lower',m]['n']<=t[k,'upper',m]['n']<=t[k,'full',m]['n'],'areas')
    return t

def summarize(rows):
    t=validate(rows)
    def combine(v):
        d={j:sum(r[j] for r in v) for j in NAMES}
        for k in ['mae_mm','mae_f_mm','px_mae']+[x+'_mm' for x in AXES if x+'_mm' in v[0]]:
            d[k]=sum(r[k] for r in v)/len(v)
        d['pooled_mm']=sum(r['mae_mm']*r['n'] for r in v)/d['n']
        return d
    report={}
    for area in AREAS:
        pair={m:combine([t[k,area,m] for k in KEYS]) for m in ALL}
        union={m:combine([t[s+'_U',area,m] for s in STATIONS]) for m in ALL}
        result=pair['M']
        delta={k:t[k,area,'M']['mae_f_mm']-t[k,area,'pc']['mae_f_mm'] for k in KEYS}
        control=min(union[m]['gross'] for m in ['F','H'])
        limit=min(union[m]['mae_mm'] for m in ['F','H'])
        gates=dict(reduce=result['gross']*10<=3*result['n_g'],
                   precision=result['mae_f_mm']<=pair['pc']['mae_f_mm']+.1,
                   protect=max(delta.values())<=1.,
                   union=union['M']['gross']<=control and union['M']['mae_mm']<=limit)
        flags={s:2*t[s,area,'raw']['other_fine']>t[s,area,'raw']['n_g'] for s in KEYS}
        report[area]=dict(checks=gates,passed=all(gates.values()),
            complement=flags,rate=1.-result['gross']/result['n_g'],delta_mm=delta,
            pair=pair,union=union)
    for a,exp in [('lower',(1348608,861420,47893)),('full',(1420202,897069,60121))]:
        need(tuple(report[a]['pair']['raw'][x] for x in ('n','n_f','n_g'))==exp,'R281')
    return dict(split='development',primary='lower',passed=report['lower']['passed'],
                union_metric='three-station equal MAE, summed gross, pooled MAE provided',areas=report)

def archive(src,dest):
    rows=load(src)['rows']
    stats=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',stats)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/'score59.py',HERE/'archive59.py',HERE.parent/'local_plane/archive50.py',
           HERE.parent/'stereo_gs/archive49.py',HOME/'predictions.json',REC/'E042/scores.json',
           REC/'E051/trials.csv',REV/'R281/README.md']
    files.extend(REV/'R278'/j for j in ('terrain278.py','reader1.json','reader2.json'))
    manifest('E059','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='1750afe8',implementation='6a094be9',frozen='7ce2994e',**cfg))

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
