"""Post-seal checks against exactly the seven authorized summary objects."""
from collections import defaultdict
import csv
from fractions import Fraction as Q
import json
from math import fsum, sqrt
import subprocess
from verify import HERE, ROOT, read_all, require, sha, export
from diagnose import METHODS, rows, saving, weighted

SHA = '692a0af9380ed6630043b7f18c8d13da17d457c3'
NAMES = 'README.md summary.json official.json strata.csv trials.csv channel.json horizontal.json'.split()


def load(name):
    require(name in NAMES, 'unlisted object')
    raw = subprocess.check_output(['git','show', SHA+':06_实验与结果/records/E014/'+name],cwd=ROOT)
    digests[name] = sha(raw)
    text = raw.decode('utf8')
    if name.endswith('.json'):
        return json.loads(text)
    if name.endswith('.csv'):
        return list(csv.DictReader(text.splitlines()))
    return text


digests = {}
worst = defaultdict(float)


def close(x, y, check, tol=2e-12):
    diff = abs(float(x)-float(y))
    require(diff <= tol*max(abs(float(y)),1.), (check,x,y))
    worst[check] = max(worst[check],diff)


def tables(bundle, official_edges, strata):
    cfg, spots, edges, _, _ = bundle
    groups = defaultdict(list)
    for e, p in zip(edges,official_edges,strict=True):
        for k in ['kind','window','a','b','weight_denominator']:
            require(e[k] == p[k], 'row '+k)
        groups[e['kind'],e['o']].append(e)
        a,b = spots[e['a']],spots[e['b']]
        valid = (a['mm'] is not None and b['mm'] is not None)
        mm = b['mm']-a['mm'] if valid else None
        require(p['reference_mm'] == (str(mm) if valid else ''), 'mm')
        for label, m in [('6','common6'),('10','common')]:
            use = a[m]['disc_full'] and b[m]['disc_full']
            require(int(p['pred'+label]) == use and int(p['valid'+label]) == (use and valid), 'mask')
        for j, k in [(2,'prior_error_m'),(3,'gs_error_m')]:
            if p['valid6']=='1':
                close(p[k],b['common6']['disc_m'][j]-a['common6']['disc_m'][j]-mm/1000,
                      'trials_residual',6e-12)
            else:
                require(not p[k], 'missing residual')
    keys=set()
    for r in strata:
        o, m, t, method = int(r['orbit']), r['mask'], r['readout'],r['method']
        keys.add((r['kind'], o, m, t, method))
        j=METHODS.index(method)
        values = []
        whole = groups[r['kind'],o]
        for e in whole:
            a,b = spots[e['a']],spots[e['b']]
            if a[m][t+'_full'] and b[m][t+'_full']:
                res=b[m][t+'_m'][j]-a[m][t+'_m'][j]-(b['mm']-a['mm'])/1000
                values.append((1/e['d'],res))
        w = fsum(wt for wt,_ in values)
        require(int(r['original']) == len(whole) and int(r['predicted']) == int(r['available'])
                == len(values),'strata counts')
        for k,value in [('available_mass',w),('original_mass',1/16),('coverage',16*w),
                        ('bias_m',fsum(wt*z for wt,z in values)/w),
                        ('mae_m',fsum(wt*abs(z) for wt,z in values)/w),
                        ('rmse_m',sqrt(fsum(wt*z*z for wt,z in values)/w))]:
            close(r[k],value,'strata_'+k,6e-12)
        for cap in (1,5,20):
            loss=fsum(wt*min(cap,abs(z)) for wt,z in values)
            close(r['observed'+str(cap)],16*loss,'strata_observed',6e-12)
            close(r['service'+str(cap)],16*(loss+cap*(1/16-w)),'strata_service',6e-12)
    require(len(keys)==len(strata)==1664,'strata key count')


def check():
    bundle = read_all()
    cfg, _, _, _, meta = bundle
    independent = json.loads((HERE/'strict.json').read_bytes())
    require(meta['input_manifest_sha256']==independent['input_manifest_sha256'],'inputs')
    with (HERE/'pairs.csv').open() as f:
        ours=list(csv.DictReader(f))[:7]
    md,s,q,st,tr,ch,h=map(load,NAMES)
    require('E014-C' in md and s['id']==q['id']=='E014' and not s['independent'],'identity')
    require(s['references_sha256']==q['references_sha256']==meta['reference_sha256']
            and s['prediction_sha256']==q['prediction_sha256'],'reference')
    require(s['statuses']==meta['statuses'] and s['reference_reasons']==meta['reasons'],'counts')
    tables(bundle,tr,st)
    exact=q['exact']
    require(exact['orbits']==cfg['orbits']==ch['orbits']==h['orbits'],'orbit order')
    pop=[z for z in rows(bundle) if z['ok']]
    orbits=cfg['orbits']
    mass=[sum((Q(16,z['d']) for z in pop if z['o']==o),Q(0)) for o in orbits]
    checked=[]
    for j,(row,spec) in enumerate(zip(ours,cfg['contrasts'],strict=True)):
        x,y,m=(spec[k]for k in ('candidate','comparator','mask'))
        key=y+'_vs_'+x
        p=exact['pairs'][key]
        z=independent['exact'][m+':'+x+'-'+y]
        gain=Q(z['gain_m'])
        cov=Q(z['coverage'])
        loo=[Q(z['loo_m'][str(o)]) for o in orbits]
        require(Q(p['net_m'])==gain and Q(p['coverage'])==cov and
                list(map(Q,p['leave_one_m']))==loo and
                list(map(Q,p['orbit_gain_m']))==[16*gain-15*t for t in loo] and
                list(map(Q,p['orbit_coverage']))==mass, 'exact '+key)
        require(Q(p['potential_low_m'])==gain-5*(1-cov) and
                Q(p['potential_high_m'])==gain+5*(1-cov), 'latent')
        f=s['groups']['same_disc'][m]['pairs'][key]['5']
        fp=q['fp_comparison'][key]
        require(p['passes']==f['passes']==fp['passes']==(row['numeric_pass']=='True')
                and p['reverse_passes']==f['reverse_passes']==fp['reverse_passes']==(row['reverse_pass']=='True')
                and not fp['changed'],'decisions')
        close(f['net_m'],gain,'floating_net_m')
        for a,b in zip(f['leave_one_m'],loo,strict=True):
            close(a,b,'floating_loo_m')
        require(h['contrasts'][j]==[y,x],'horizontal order')
        close(h['nominal']['gain_m'][j],gain,'horizontal_nominal_m')
        for rad in ['3','6']:
            d=h['radii'][rad]
            incl=[r for r in pop if r['box'+rad]]
            require(len(incl)==d['support_counts'][9],'box count')
            close(weighted(incl),d['weights'][9],'core_mass')
            value=weighted(incl,lambda t:saving(t,x,y))
            close(d['nominal_core_m'][j],value,'core_m')
            close(d['nominal_excluded_m'][j],float(gain)-value,'excluded_m')
        a=ch['contrasts'][j]
        require((a['candidate'],a['comparator'],a['mask'])==(x,y,m),'channel order')
        for radius,cs in a['channel'].items():
            for i,ds in enumerate(cs['bias_m']):
                require(max(map(abs,ds))<=float(radius),'channel box')
                value=weighted(pop,lambda t:saving(t,x,y,change=ds[t['beam'][1]-1]-ds[t['beam'][0]-1]))
                close(cs['witnessed_m'][i],value,'shared_channels_m')
        # Per selected frame, use the comparator or candidate predictions as
        # replacement truth at every beam simultaneously, preserving cycle closure.
        bad=a['one_bad_frame']
        for i,records in enumerate(bad['records']):
            ids={str(o)+'/'+str(r) for o,r in zip(orbits,records,strict=True) if r is not None}
            actual=fsum(t['w']*(saving(t,x,y) if t['frame'] not in ids
                                else (2*i-1)*min(5,abs(t[x]-t[y]))) for t in pop)
            close(actual,bad['witnessed_m'][i],'corrupted_frame_witness_m')
            best=0.
            for o in orbits:
                possible=defaultdict(float)
                for t in pop:
                    if t['o']==o:
                        possible[t['frame']]+=t['w']*((2*i-1)*min(5,abs(t[x]-t[y]))-saving(t,x,y))
                best+=(min if i==0 else max)([0.,*possible.values()])
            close(float(gain)+best,bad['outer_m'][i],'corrupted_frame_bound_m')
        checked.append(key)
    require(not exact['secondary']['all_pass'] and not s['secondary']['all_pass'] and
            not exact['primary']['passes'] and not s['primary']['passes'],'summary')
    out=dict(commit=SHA, file_sha256=digests, official_pair_keys=checked, exact_pairs=7,
             exact_loo=112, exact_orbit_coverage=112, exact_orbit_gain=112, trials=len(tr),
             strata=len(st), checked_channel_witnesses=28, checked_frame_extremes=14,
             max_abs_delta=dict(worst),horizontal_nodes_recomputed=False,
             summary_extension_only=s['secondary']['extension'])
    export('match.json',out)


if __name__=='__main__':
    check()
