"""E057. Recompute coverage, denominators and preregistered decisions from counts."""
from pathlib import Path
import shutil
import sys
import math
from trial57 import KEYS,HERE,REC,load,save,need
from patch57 import POOLS,STATES
from archive50 import write,manifest
from archive49 import read

HOME=REC/'E057'
REV=REC.parent/'reviews'
LAYERS=('all','fine','mid','gross','both','rescued','big','good_raw','rescue','bad',
        'other','harm','possible','eligible','common','alt','photo_common')
ARMS=('raw','G','D','F','V','I','X','H','HF','HD','T0','oracle','alt')

def add(rows):
    return {j:sum(a[j] for a in rows) for j in rows[0] if j not in ('pool','pair','layer')}
def ratio(a,b):
    return a/b if b else None

def summarize(rows):
    t={(r['pool'],r['pair'],r['layer']):r for r in rows}
    need(len(t)==len(rows)==len(POOLS)*(len(KEYS)*len(LAYERS)+4),'row count')
    old={(r['pair'],r['layer']):r for r in read(REC/'E056/trials.csv') if r['mode']=='raw'}
    keys=set(rows[0])
    integral=[k for k in keys if k not in ('pool','pair','layer','best_px') and not
              k.startswith(('error_','pixel_'))]
    for (p,k,l),a in t.items():
        n=a['n']
        need(p in POOLS and k in KEYS and (l in LAYERS or l.startswith('blob_')),'key')
        need(keys==set(a),'columns')
        if (k,l) in old:
            need(n==old[k,l]['n'] and abs(a['error_raw']-old[k,l]['best_err'])<1e-7,'raw E056')
        for f in integral:
            need(isinstance(a[f],int) and 0<=a[f]<=max(n,a['unrated'] if f.startswith('unrated') else 0),'count')
        for f in ('s_', 'base_', 'alt_'):
            need(sum(a[f+b] for b in STATES)==n,'state total')
        need(a['available']==n-a['alt_absent']==a['choose_alt'],'pool')
        need(a['common']<=a['eligible']<=a['available'],'gate')
        for arm in ARMS:
            need(a['gross_'+arm]==a['gross_raw']+a['added_'+arm]-a['rescued_'+arm],'gross')
            need(a['choose_'+arm]<=a['available'] and a['gross_'+arm]>=a['gross_oracle'],'switch')
            need(math.isfinite(a['error_'+arm]) and a['error_'+arm]+1e-8>=a['error_oracle'],'bound')
            need(a['one_'+arm]<=a['best_one'],'pixel')
        need(a['choose_HF']<=a['choose_H']<=a['choose_G']<=a['eligible'],'joint')
        for arm in 'DFVIX':
            need(a['common_'+arm]<=a['choose_'+arm]<=a['support_'+arm]<=a['eligible'],'texture')
        for code in ('F','V','I'):
            need(a['flip_'+code]<=a['gain_'+code]<=a['common'],'gain')
    results={}
    for p in POOLS:
        output={}
        for station,subset in [('A',KEYS[:2]),('B',KEYS[2:]),('both',KEYS)]:
            def group(layer):
                return add([t[p,k,layer] for k in subset])
            a=group('all')
            for pieces,target in [(('fine','mid','gross'),'all'),(('both','rescued'),'gross'),
                                  (('rescue','good_raw','bad','other'),'alt')]:
                for f in integral:
                    if not f.startswith('unrated'):
                        need(sum(group(s)[f] for s in pieces)==group(target)[f],f)
            for layer,key in [('alt','available'),('common','common'),('eligible','eligible'),
                              ('possible','rescued_oracle')]:
                need(group(layer)['n']==a[key],layer)
            for f in integral:
                need(sum(v[f] for (m,k,l),v in t.items() if m==p and k in subset
                         and l.startswith('blob_'))==group('big')[f],'big '+f)
            def equal_pair(arm):
                pairs=[t[p,k,'fine'] for k in subset]
                return sum(x['error_'+arm]/x['n'] for x in pairs)/len(pairs)
            r,b=group('rescue'),group('harm')
            stats={}
            for code in ARMS:
                g=a['gross_'+code]
                stats[code]=dict(gross=g,rescued=a['rescued_'+code],added=a['added_'+code],
                                 moves=a['choose_'+code],one=a['one_'+code],mae=a['error_'+code]/a['n'],
                                 fine_macro=equal_pair(code),hit=r['choose_'+code],harm=b['choose_'+code])
            diag={}
            for layer in ('all','rescue','good_raw','bad','harm','other','possible','gross','fine'):
                v=group(layer)
                diag[layer]={x:v[x] for x in ('n','eligible','common','available','image_D','unrated',
                    'unrated_h','unrated_g','unrated_alt','gain_F','gain_V','flip_F','flip_V',
                    *('s_'+x for x in STATES),*('base_'+x for x in STATES),
                    *('common_'+x for x in ('G','H','D','F','V','I','X')))}
            def rate(v,j):
                return ratio(v['common_'+j],v['common'])
            enough=blur=None
            if r['common'] and b['common']:
                enough=rate(r,'G')>=.85 and all(rate(b,'G')<rate(b,j) for j in ('F','D'))
                blur=(r['common_F']-r['common_D'])*20>=r['common'] and rate(b,'F')<=rate(b,'D')
            output[station]=dict(arms=stats,coverage=diag,common_geometry=enough,common_blur=blur)
        raw,h=[output['both']['arms'][j] for j in ('raw','H')]
        r=output['both']['coverage']['rescue']
        rules=dict(gross=h['gross']*10<=raw['gross']*9,mae=h['mae']<raw['mae'],
                   fine=h['fine_macro']-raw['fine_macro']<=.0001,
                   station=all(output[i]['arms']['H']['gross']<=output[i]['arms']['raw']['gross']
                               for i in ('A','B')),
                   rescued=h['hit']*4>=r['n'] if r['n'] else None)
        results[p]=dict(gates=rules,passed=all(rules.values()) if r['n'] else None,**output)
    need(results['T']['both']['arms']['raw']['gross']==45704,'original')
    return dict(split='development',main='T',**results)

def archive(src,dest):
    rows=load(src)['rows']
    stats=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',stats)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/'score57.py',HERE/'archive57.py',HERE.parent/'local_plane/archive50.py',
           HERE.parent/'stereo_gs/archive49.py',HERE.parent/'stereo_gs/score49.py',
           HERE.parent/'ray_search/score56.py',HERE.parent/'ray_search/trial56.py',
           HERE.parent/'ray_search/search56.py',REV/'R258/audit.py',REV/'R251/metrics.csv',
           REV/'R261/blocks.csv',REC/'E042/scores.json',REC/'E049/predictions.json',
           REC/'E053/manifest.json',REC/'E053/trials.csv',REC/'E056/trials.csv',HOME/'predictions.json']
    manifest('E057','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='76e97af0',implementation='f44505d9',frozen='bd2e2b73',**cfg))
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
