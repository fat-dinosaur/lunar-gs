"""Small public summaries: no images, individual kernel rows or pixel coordinates."""
from restart88 import *


def shared(root,out):
    area,o = [x[1] for x in masks(root)]
    roles = ['photo','mix','group']
    mask,delta = {},{}
    for j in roles:
        z,w = [data(p/'final_right.npz',('z',))['z'].astype(float) for p in where(root,j)]
        mask[j] = area&(z>0)&(w>0)
        delta[j] = abs(z-w)*1000
    answer = mask['photo']
    old = data(root/'photo/initial_right.npz',('z',))['z']>0
    common = answer&mask['mix']&mask['group']
    total = delta['photo'][answer].sum()
    def block(m):
        gap = delta['photo'][m]
        return dict(n=gap.size,mean=gap.mean(),share=gap.sum()/total,metre=(gap>1000).sum())
    return dict(common={k:delta[k][common].mean() for k in roles},
                same=block(common),other=block(answer&~common),initial=block(answer&old),
                filled=block(answer&~old),proxy=block(answer&o),rest=block(answer&~o))


def digest(root,out):
    proof = load(out/'identity.json')
    s = load(out/'steps.json')
    f = load(out/'frames.json')
    report = dict(identity=proof,shared=shared(root,out),native={},trajectory={})
    for j in JOBS:
        cols = {}
        for eye in ('left','right'):
            d = f[j][eye]
            cols[eye] = {key:v for key,v in d['domain'].items() if not key.startswith('peak')}
            cols[eye]['bound'] = d['bound']
        report['native'][j] = cols
        report['trajectory'][j] = dict(first=s[j]['first'],far10=s[j]['n_far'],
              max_init_m=s[j]['max_init_m'],end_max_mm=s[j]['end']['max_z_mm'],
              end_mean_mm=s[j]['end']['mean_z_mm'])
    for key in ('min_alpha','max_z','mass'):
        report[key] = f['photo']['right'][key]
    decision = load(out/'explain.json')
    for key in ('photo','mix'):
        for row in decision['early'][key]:
            if row['first']:
                row['first'] = {k:row['first'][k] for k in ('dim','ulps')}
    for key in ('peak_source',):
        del decision[key]
    def slim(m):
        return {k:v for k,v in m.items() if k not in ('screen',)}
    decision['peak'] = [slim(m) for m in decision['peak']]
    for key,item in decision.items():
        if isinstance(item,list) and item and 'ray' in item[0]:
            for m in item:
                m['ray'] = slim(m['ray'])
    report['posthoc'] = decision
    report['ray'] = {}
    for j in ('photo','mix','group'):
        r = load(out/(j+'_rays.json'))
        report['ray'][j] = {}
        for key,t in r.items():
            report['ray'][j][key] = {p:t[p] for p in ('n','native_mean','checks','full','fixed',
               'drop_far','drop_tail','order0','order1','switch','switch_share','total_center','total_weight','id_error_mm')}
    lab = load(out/'timeline.json')
    frames = load(out/'photo_steps.json')
    report['temporal'] = []
    for j in (0,1,2,5,9,10,13,15,20,25,30,40,50,60):
        a,r = lab['observations'][j],frames[j]
        report['temporal'].append(dict(step=j,changed=r['n'],above=r['above'],
            pass_count=r['above_blocks'],max_D=r['max_D'],max_z_mm=r['max_z_mm'],
            provisional=a['system'],far_width=[w['median_px'] for w in a['halves']]))
    return report


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:])
    q = digest(root,out)
    save(out/'evidence.json',q)
    print(q['shared'])
    print(sha(out/'evidence.json'))
