"""Rebuild E056 hit rates and decisions from the public pairs and block counts."""
from pathlib import Path
import shutil
import sys
from trial56 import HERE,KEYS,REC,load,save,need
from archive50 import write,manifest
from archive49 import read

HOME=REC/'E056'
REV=REC.parent/'reviews'
METHODS=('C','Z','T','X','XZ','Csmall','Cdual','Zsmall','Zdual','Tsmall','Tdual',
         'T15','T31','raw','photo','old','old_T')
LAYERS=('all','fine','mid','gross','rescued','both','new','big','inside','rim','outside','matched')
COUNTS=('n','found','complete','half','one','two','meter','quarter','first_only',
        'last_only','tied','tie_one')
SUMS=('fallback_err','best_err','best_disp')

def total(part):
    amounts={k:sum(row[k] for row in part) for k in (*COUNTS,*SUMS)}
    if amounts['found']:
        amounts.update(mae=amounts['best_err']/amounts['found'],
                       disparity=amounts['best_disp']/amounts['found'])
    if amounts['n']:
        amounts.update(fallback=amounts['fallback_err']/amounts['n'],
                       rate=amounts['one']/amounts['n'])
    return amounts

def summarize(rows):
    t={(a['mode'],a['pair'],a['layer']):a for a in rows}
    need(len(rows)==len(t)==len(METHODS)*(len(KEYS)*len(LAYERS)+10),'dimensions')
    details=read(REV/'R261/blocks.csv')
    for a in rows:
        m,k,s=a['mode'],a['pair'],a['layer']
        n=a['n']
        need(k in KEYS and m in METHODS and all(0<=a[v]<=n for v in COUNTS),'range')
        need(a['quarter']<=a['meter']<=a['found'] and a['complete']<=a['found']
             and a['half']<=a['one']<=a['two']<=a['found'] and a['n']==t['raw',k,s]['n'],
             'subsets')
        need(a['first_only']+a['last_only']<=a['one'] and a['tie_one']<=min(a['tied'],a['one']),
             'ties')
        if m=='old_T':
            need(all(a[c]>=max(t['old',k,s][c],t['T',k,s][c])
                     for c in ('one','two','meter','quarter','half')),'union')
        if m=='T':
            need(a['one']==t['T15',k,s]['one']+a['last_only'],'first peak')
    for k in KEYS:
        for method in METHODS:
            for complete,parts in (('all',['fine','mid','gross']),('gross',['rescued','both']),
                                   ('gross',['outside','big']),('big',['inside','rim'])):
                for col in COUNTS:
                    need(sum(t[method,k,p][col] for p in parts)==t[method,k,complete][col],
                         'count partition')
    for method in METHODS:
        bound=[]
        for d in details:
            k=d['pair']
            s=f"blob_{d['first_row']}_{d['xmin']}"
            need(t[method,k,s]['n']==d['n'] and t['photo',k,s]['meter']==d['rescued'],'component')
            bound.append((k,s))
        for part,suffix in (('inside','_inside'),('big','')):
            for c in COUNTS:
                need(sum(t[method,k,s+suffix][c] for k,s in bound)==
                     sum(t[method,k,part][c] for k in KEYS),'R261 total')
    stats={m:{s:total([t[m,k,s] for k in KEYS]) for s in LAYERS} for m in METHODS}
    expect=dict(all=1420202,fine=897069,mid=463012,gross=60121,
                rescued=47126,both=12995,new=5767,big=34650,outside=25471)
    need(all(stats['raw'][s]['n']==n for s,n in expect.items()),'R251')
    need(stats['photo']['big']['meter']==33243 and stats['old']['gross']['meter']==47126
         and stats['raw']['gross']['meter']==0 and stats['photo']['both']['meter']==0,'meter')
    def count(m):
        return stats[m]['gross']['one']
    t1=count('T')
    n=expect['gross']
    rules=dict(rescued=stats['T']['rescued']['one']*100>=65*expect['rescued'],
               old=(t1-count('old'))*100>=10*n,
               slope=(t1-count('Z'))*100>=2*n,
               negative=(t1-count('X'))*100>=10*n)
    limit=load(HOME/'predictions.json')['blocks']
    need(len(limit)==36 and sum(a['n'] for a in limit.values())==2854979,'image predictions')
    return dict(split='development',primary='T',gates=rules,passed=all(rules.values()),
                goal75=t1*4>=3*n,beats_C=t1>=count('C'),stats=stats)

def archive(src,dest):
    rows=load(src)['rows']
    stats=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',stats)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/'score56.py',HERE/'archive56.py',HERE.parent/'local_plane/archive50.py',
           HERE.parent/'stereo_gs/archive49.py',HERE.parent/'stereo_gs/score49.py',
           REV/'R258/audit.py',REV/'R251/metrics.csv',REV/'R261/blocks.csv',
           REC/'E042/scores.json',REC/'E049/predictions.json',REC/'E053/manifest.json',
           REC/'E053/trials.csv',HOME/'predictions.json']
    manifest('E056','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='f7c112e8',implementation='1afca3dc',**cfg))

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
