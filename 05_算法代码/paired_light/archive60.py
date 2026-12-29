"""Verify E060 without any original pictures. Counterfactual endpoints are kept separate."""
import sys
import shutil
from pathlib import Path
from measure60 import ZONES,AXES,ALL,AREAS
from trial60 import HERE,REC,KEYS,need,load,save
from archive50 import manifest,write
from archive49 import read
HOME=REC/'E060'
REV=REC.parent/'reviews'
STATS=('n','gross','native_n','native_gross','common_n','common_gross','edge_n','edge_gross','fine')
PAIRED=('n_f','n_g','fine_bad','keep_bad','new_bad','gross_fine',*[x+'_n' for x in ZONES])
ERRORS=('mae_mm','native_mae_mm','common_mae_mm')
FINE=('mae_f_mm','pc_mm',*[x+'_mm' for x in AXES],*[x+'_delta' for x in ZONES])

def check_table(rows,arms,old):
    t={(r['pair'],r['area'],r['method']):r for r in rows}
    need(len(t)==len(rows)==len(arms)*9*len(AREAS),'counts')
    for (pair,key,mode),r in t.items():
        tag=pair.split('_')[1]
        need(key in AREAS and mode in arms and (pair in KEYS or pair in ('A_U','B_U','C_U')),'ID')
        k0=old[pair,key,'M']
        need(k0['n']==r['n'] and 0<r['common_n']<=r['native_n']<=r['n'],'support')
        need(0<=r['common_gross']<=r['native_gross']<=r['gross']<=r['n'],'ordering')
        need(r['gross']-r['native_gross']<=r['n']-r['native_n'],'fallback')
        need(t[pair,key,'M']['common_n']==r['common_n'],'same support')
        for j in STATS+(() if tag=='U' else PAIRED):
            need(0<=r[j]<=r['n'],'count '+j)
        need(0<=r['edge_gross']<=min(r['edge_n'],r['gross']),'limit')
        if tag!='U':
            need(r['n_g']==k0['n_g'] and r['n_f']==k0['n_f'],'paired coverage')
            need(r['fine_bad']<=r['new_bad'] and r['gross']==r['new_bad']+r['keep_bad'],'status')
            need(sum(r[j+'_n'] for j in ZONES)==r['n_f'] and r['severe_n']==r['fine_bad'],'tail')
            need(abs(sum(r[j+'_delta'] for j in ZONES)+r['pc_mm']-r['mae_f_mm'])<1.e-8,'contribution')
            need(abs(r['pc_mm']-old[pair,key,'pc']['mae_f_mm'])<1.e-8,'PC')
            for x in AXES:
                need(k0[x+'_n']==r[x+'_n'] and r[x+'_mm']>=0,'gap')
        if mode in ('M','H','F'):
            ref=old[pair,key,mode]
            fields=['gross','fine','mae_mm']
            if tag!='U':
                fields+=['mae_f_mm','fine_bad','gross_fine']+[x+'_mm' for x in AXES]
            need(all(abs(ref[j]-r[j])<1.e-8 for j in fields),'archived control')
    return t

def compress(t,key,arms,paired):
    keys=KEYS if paired else ('A_U','B_U','C_U')
    result={}
    for m in arms:
        v=[t[k,key,m] for k in keys]
        obj={j:sum(r[j] for r in v) for j in STATS+(PAIRED if paired else ())}
        for j in ERRORS+(FINE if paired else ()):
            obj[j]=sum(r[j] for r in v)/len(v)
        obj['pooled_mm']=sum(r['n']*r['mae_mm'] for r in v)/obj['n']
        result[m]=obj
    return result

def summarize(rows):
    old={(r['pair'],r['area'],r['method']):r for r in read(REC/'E059/trials.csv')}
    t=check_table(rows,ALL,old)
    stats={}
    for area in AREAS:
        p=compress(t,area,ALL,True)
        u=compress(t,area,ALL,False)
        wins=sum(t[k,area,'N4']['gross']<t[k,area,'D4']['gross'] for k in KEYS)
        r=p['N4']
        delta={k:t[k,area,'N4']['mae_f_mm']-t[k,area,'N4']['pc_mm'] for k in KEYS}
        gates=dict(union=all(u['N4'][x]<=u[m][x] for x in ('gross','mae_mm') for m in ('M','H')),
                   protection=r['mae_f_mm']<=r['pc_mm']+.1 and max(delta.values())<=1. and
                              r['fine_bad']<=p['M']['fine_bad'],
                   correction=r['gross_fine']>=p['M']['gross_fine'] and wins>=4)
        stats[area]=dict(pair=p,union=u,wins=wins,checks=gates,passed=all(gates.values()),delta=delta)
    return dict(split='development',primary='lower',passed=stats['lower']['passed'],areas=stats)

def archive(src,dest):
    rows=load(src)['rows']
    stats=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',stats)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/'measure60.py',HERE/'archive60.py',HERE/'score59.py',HERE.parent/'local_plane/archive50.py',
           HERE.parent/'stereo_gs/archive49.py',HOME/'predictions.json',REC/'E042/scores.json',
           REC/'E059/trials.csv']
    files.extend(REV/'R278'/j for j in ('terrain278.py','reader1.json','reader2.json'))
    manifest('E060','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='c1276803',implementation='ad100693',frozen='8a4db3d4',**cfg))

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
