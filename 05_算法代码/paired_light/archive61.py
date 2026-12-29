"""Recompute all four E061 decisions from the published tallies."""
import sys
import shutil
from pathlib import Path
from archive60 import (KEYS, AREAS, AXES, STATS, PAIRED, ERRORS, FINE, REV,
                       need, save, load, write, read, manifest, check_table, compress)
from trial61 import ARMS, BASE, HERE, REC, source
HOME=REC/'E061'
ALL=(*BASE,*ARMS)

def summarize(rows):
    old={(r['pair'],r['area'],r['method']):r for r in read(REC/'E059/trials.csv')}
    prev={(r['pair'],r['area'],r['method']):r for r in read(REC/'E060/trials.csv')}
    t=check_table(rows,ALL,old)
    for (k,area,m),r in t.items():
        need(r['n']==r['common_n']==r['native_n'] and
             r['gross']==r['common_gross']==r['native_gross'],'complete coverage')
        for j in ERRORS:
            need(abs(r[j]-r['mae_mm'])<1.e-8,'equal support')
        if m in BASE:
            q=prev[k,area,m]
            for j in STATS+ERRORS+(() if k.endswith('_U') else PAIRED+FINE):
                if not j.startswith('common_'):
                    need(abs(r[j]-q[j])<1.e-8,'E060 comparator')
    stats={}
    for area in AREAS:
        p=compress(t,area,ALL,True)
        u=compress(t,area,ALL,False)
        g=p['G']
        a=p['N0']
        delta={k:t[k,area,'G']['mae_f_mm']-t[k,area,'G']['pc_mm'] for k in KEYS}
        attribution={m:dict(fine=g['mae_f_mm']<=.98*p[m]['mae_f_mm'],
                            gap=g['x4_mm']<=.98*p[m]['x4_mm'],gross=u['G']['gross']<=u[m]['gross'])
                     for m in ('C','P','U','I')}
        gates=dict(union=all(u['G'][x]<=u['N0'][x] for x in ('gross','mae_mm')),
                   protection=g['mae_f_mm']<=g['pc_mm']+.1 and max(delta.values())<=1. and
                              g['fine_bad']<=a['fine_bad'],
                   relief=all(g[x+'_mm']<=(1. if x=='x4' else 1.05)*a[x+'_mm'] for x in AXES),
                   kernel=all(all(a0.values()) for a0 in attribution.values()))
        stats[area]=dict(pair=p,union=u,checks=gates,passed=all(gates.values()),delta=delta,
                         attribution=attribution)
    meta=load(HOME/'predictions.json')
    clouds=[r for s in meta['stations'].values() for r in s['clouds'].values()]
    need(len(clouds)==18 and meta['settings']['code']==source(),'cloud provenance')
    geom={k:sum(r[k] for r in clouds) for k in ('n','repairs','rays')}
    for k in ('uv_px','disparity_px','kernel'):
        geom[k]=max(r[k] for r in clouds)
        need(0<=geom[k]<1.e-8,'3D verification')
    return dict(split='development',primary='lower',passed=stats['lower']['passed'],areas=stats,geometry=geom)

def archive(src,dest):
    rows=load(src)['rows']
    stats=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',stats)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/'measure60.py',HERE/'archive60.py',HERE/'score61.py',HERE/'archive61.py',
           HERE/'score59.py',HERE.parent/'local_plane/archive50.py',HERE.parent/'stereo_gs/archive49.py',
           HOME/'predictions.json',REC/'E042/scores.json',REC/'E059/trials.csv',REC/'E060/trials.csv']
    files.extend(REV/'R278'/j for j in ('terrain278.py','reader1.json','reader2.json'))
    manifest('E061','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='9337c05c',implementation='aac44c85',frozen='96d84151',**cfg))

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
