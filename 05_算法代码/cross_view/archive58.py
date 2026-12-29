"""E058. Recompute counts under frozen semantic layers. No image or mask required."""
from pathlib import Path
import shutil
import sys
from trial58 import HERE,REC,TOPS,KEYS,load,save,need
from score58 import POOLS,REGIONS,LAYERS,STATES
from archive50 import write,manifest
from archive49 import read
HOME=REC/'E058'
REV=REC.parent/'reviews'
def ratio(x,y):
    return x/y if y else None

def add(a):
    return {j:sum(r[j] for r in a) for j in a[0] if j not in ('pair','area','pool','layer')}

def validate(rows):
    t={(r['pair'],r['pool'],r['area'],r['layer']):r for r in rows}
    need(len(t)==len(rows)==len(KEYS)*len(REGIONS)*len(POOLS)*len(LAYERS),'rows')
    old={(r['pair'],r['layer']):r for r in read(REC/'E057/trials.csv') if r['pool']=='T'}
    for (k,p,g,l),row in t.items():
        n=row['n']
        need(k in KEYS and p in POOLS and g in REGIONS and l in LAYERS,'combination')
        num=[f for f,x in row.items() if isinstance(x,int)]
        need(all(0<=row[f]<=n for f in num),'field')
        need(row['deep']+row['shallow']==row['raw_gross'],'sign')
        need(row['near']+row['far']==row['jump']<=row['has'],'motion')
        need(row['H_move']<=row['E_move']<=row['jump']==row['M_move'],'gates')
        need(row['pro_50']<=row['pro_meter']<=row['has'],'visibility')
        need(row['raw_error']>=0. and row['prop_error']>=0.,'risk')
        for mode in ('H','M','E','X','Y','B','D','K','J') if p=='N' else ('H','M','E'):
            need(row[mode+'_gross']==row['raw_gross']-row[mode+'_fixed']+row[mode+'_new'],'gross')
            need(row[mode+'_hit']<=row['rescue'] and row[mode+'_harm']<=row['risk'],'error')
        if p=='T':
            for side in ('alt_','base_'):
                need(sum(row[side+tag] for tag in STATES)==n,'state')
        if g=='full' and l in ('all','fine','gross'):
            h=old[k,l]
            need(n==h['n'] and row['raw_gross']==h['gross_raw']
                 and abs(h['error_raw']-row['raw_error'])<1e-7,'raw E057')
            if p=='T' and l=='all':
                need(row['rescue']==old[k,'rescue']['n'] and
                     row['risk']==old[k,'harm']['n'],'pool E057')
        if g in ('full','upper'):
            parts=('lower','band') if g=='upper' else ('lower','band','other','unresolved')
            need(all(sum(t[k,p,i,l][f] for i in parts)==row[f] for f in num),'area partition')
        if l=='all':
            for field in ('rescue','risk','gross'):
                need(t[k,p,g,field]['n']==row['raw_gross' if field=='gross' else field],'subset')
        if l=='common' and p!='T':
            need(row['has']==n==t[k,'N',g,l]['n'],'matched')
        if l=='same' and p in ('N','G','U'):
            need(row['has']==n==t[k,'N',g,l]['n'],'blend')
    return t

def summarize(rows):
    t=validate(rows)
    report={}
    for region in REGIONS:
        def data(p,l='all',subset=KEYS):
            return add([t[k,p,region,l] for k in subset])
        a=data('N')
        n=a['n']
        den=[t[k,'N',region,'fine'] for k in KEYS]
        def avg(key):
            if all(r['n'] for r in den):
                return sum(r[key]/r['n'] for r in den)/len(den)
            return None
        inc=avg('H_error')-avg('raw_error') if avg('raw_error') is not None else None
        pair=[data('N',subset=KEYS[:2]),data('N',subset=KEYS[2:])]
        rules=dict(gross=a['H_gross']*10<=a['raw_gross']*9 if a['raw_gross'] else None,
                   mae=a['H_error']<a['raw_error'] if n else None,
                   station=all(v['H_gross']<=v['raw_gross'] for v in pair),
                   fine=inc<=.0001 if inc is not None else None,
                   hit=a['H_hit']*4>=a['rescue'] if a['rescue'] else None)
        if a['rescue']:
            concentrated=max(v['rescue'] for v in pair)/a['rescue']
        else:
            concentrated=None
        numeric=all(rules.values()) if None not in rules.values() else None
        evidence=a['raw_gross']>=100 and a['rescue']>=30 and concentrated<=.95
        stats={}
        for p in POOLS:
            allp=data(p)
            each={}
            for l in ('gross','common','same','fine'):
                r=data(p,l)
                each[l]=dict(n=r['n'],has=r['has'],one=r['pro_one'],accurate=r['pro_50'],
                             meter=r['pro_meter'],mae=ratio(r['prop_error'],r['has']))
            stats[p]={j:allp[j] for j in ('has','jump','rescue','risk','E_hit','E_harm',
                    'H_move','H_fixed','H_new','H_hit','H_harm','H_gross','M_fixed','M_new')}
            stats[p].update(each)
        report[region]=dict(n=n,gross=a['raw_gross'],supply=ratio(a['rescue'],a['raw_gross']),
                raw=ratio(a['raw_error'],n),joint=ratio(a['H_error'],n),deep=a['deep'],gates=rules,
                fine_raw=avg('raw_error'),fine_joint=avg('H_error'),max_share=concentrated,
                passed=numeric,sufficient=evidence,methods=stats)
    prior=report['lower']
    t1=prior['methods']['T']
    rt=ratio(t1['E_hit'],t1['rescue'])
    harm=ratio(t1['E_harm'],t1['risk'])
    ast=[t[k,'N','lower','all'] for k in KEYS[:2]]
    deep=ratio(sum(a['deep'] for a in ast),sum(a['raw_gross'] for a in ast))
    supply=prior['supply']
    stop=supply<.2 or rt<.5 or harm>.015
    promote=supply>=.3 and deep>.8 and rt>.6 and harm<.005
    lock=load(HOME/'predictions.json')['blocks']
    y=[lock[f'{key}_{top}'] for key in KEYS for top in TOPS]
    missing=dict(n=sum(r['missing'] for r in y),
                 coverage={p:sum(r['on_missing'][p] for r in y) for p in POOLS[1:]})
    need(report['full']['n']==811896 and report['full']['gross']==45704,'E057')
    return dict(split='development',scope='A_B_T11',decision='lower',stop=stop,promote=promote,
                E_hit_rate=rt,E_harm_rate=harm,A_deep=deep,missing=missing,regions=report)

def archive(src,dest):
    rows=load(src)['rows']
    stats=summarize(rows)
    dest.mkdir(parents=True)
    write(dest/'trials.csv',rows)
    save(dest/'summary.json',stats)
    cfg=load(HOME/'predictions.json')['settings']
    files=[HERE/'score58.py',HERE/'archive58.py',HERE/'score57.py',
           HERE.parent/'local_plane/archive50.py',HERE.parent/'stereo_gs/archive49.py',
           HERE.parent/'stereo_gs/score49.py',HERE.parent/'ray_search/score56.py',
           HERE.parent/'ray_search/trial56.py',HERE.parent/'ray_search/search56.py',
           REV/'R258/audit.py',REV/'R251/metrics.csv',REC/'E042/scores.json',
           REC/'E049/predictions.json',REC/'E053/manifest.json',REC/'E053/trials.csv',
           REC/'E057/trials.csv',HOME/'predictions.json']
    files.extend(REV/'R278'/j for j in ('terrain278.py','reader1.json','reader2.json'))
    manifest('E058','observation',cfg.pop('code'),files,dest,len(rows),
             dict(registration='a4be24b7',implementation='f9e97e34',frozen='97df6af4',**cfg))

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
