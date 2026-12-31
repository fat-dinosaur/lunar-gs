"""Native frames: reference-free denominators, partition, and conditional centre-only bounds."""
from restart88 import *


def quant(x):
    return np.quantile(x,[0,.5,.9,.95,.99,.999,1]).tolist() if x.size else []


def summary(pair,area,fb,strict=True):
    (x,y) = pair
    a,b = x['alpha'],y['alpha']
    z,t = x['z'],y['z']
    both = area&(z>0)&(t>0)
    d = abs(z[both].astype(float)-t[both])*1000
    m = dict(total=int(area.sum()),common=len(d),only0=int((area&(z>0)&(t==0)).sum()),
             only1=int((area&(t>0)&(z==0)).sum()),empty=int((area&(z==0)&(t==0)).sum()),
             sum_mm=float(d.sum()))
    if not len(d):
        return m
    loc = np.unravel_index(np.flatnonzero(both)[d.argmax()],area.shape)
    u,v = z[both].astype(float),t[both].astype(float)
    m.update(mean_mm=d.mean(),max_mm=d.max(),over1mm=int((d>1).sum()),over1m=int((d>1000).sum()),
             disparity_px=(fb*abs(1/u-1/v)).mean(),image=abs(x['image'][both].astype(float)-y['image'][both]).mean(),
             alpha=abs(a[both].astype(float)-b[both]).mean())
    if strict:
        high = np.sort(d)
        keep = high[:int(.99*len(high))]
        m.update(quant_mm=quant(d),trim99=keep.mean(),cap1m=np.minimum(d,1000).mean(),
                 tail_share=float(1-keep.sum()/max(1.e-90,d.sum())) if d.sum() else 0.,
                 peak_yx=list(map(int,loc)),peak_frames=[[float(p[key][loc]) for key in ('z','image','alpha')] for p in pair])
    return m


def bound(pair,area,states):
    z,t = (f['z'] for f in pair)
    ok = area&(z>0)&(t>0)
    a = np.minimum(*[f['alpha'][ok] for f in pair]).astype(float)
    d = abs(z[ok].astype(float)-t[ok])*1000.
    raw = abs(states[0]['xyz'][:,2].astype(float)-states[1]['xyz'][:,2])*1000.
    mass = .5*(pair[0]['mass'].astype(float)+pair[1]['mass'])
    weight = mass@raw
    # Any normalized nonnegative weights imply |centre-only term| <= largest centre drift.
    direct = np.maximum(0,d-raw.max()).sum()
    curves = []
    for tau in (.003,.01,.03,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.):
        w = np.minimum(1.,a/tau)
        for cutoff in (0.,1.,10.,50.,100.,250.,500.):
            rhs = float(mass@np.maximum(0,raw-cutoff))/tau
            lhs = w@np.maximum(0,d-cutoff)
            curves.append((float(max(0,lhs-rhs)),tau,cutoff,lhs,rhs))
    best = max(curves)
    return dict(max_center_mm=raw.max(),avg_center_mm=raw.mean(),center_weight_cost_mm=weight,
                direct_lower_mm=direct/len(d),direct_fraction=direct/max(1.e-12,d.sum()),
                conditional_mm=best[0]/len(d),fraction=best[0]/max(1.e-12,d.sum()),
                tau=best[1],K=best[2],lhs=best[3],rhs=best[4],
                doubled_cost_fraction=max(0,best[3]-2*best[4])/max(1.e-12,d.sum()))


def components(s,frame,init,area):
    z = s['xyz'][:,2].astype(float)
    mass = frame['mass'].astype(float)
    a = frame['alpha'][area].astype(float)
    b = frame['z'][area].astype(float)
    w = float(mass.sum())
    need(abs(w-a.sum()) <= 1.e-5*max(1.,w),'alpha conservation')
    report = dict(total_mass=w,alpha_rel=abs(a.sum()-w)/w,
                  az_rel=abs(a@b-mass@z)/max(1.,mass@z),mass_max=float(mass.max()))
    old = init['born']==0
    z0 = init['xyz'][:,2].astype(float)
    cuts = dict(O=old,H=~old,far=z0>=10,tail=z0>=30,very_far=z0>=50)
    for key,mask in cuts.items():
        report[key] = dict(n=int(mask.sum()),active=int(np.sum(mask&(mass>0))),
             mass=mass[mask].sum()/w,az=mass[mask]@z[mask]/(mass@z),
             max_radius=float(frame['radius'][mask].max(initial=0)))
    return report


def process(root,job,k,loss,old):
    paths = where(root,job)
    states = [data(path/'final.npz') for path in paths]
    init = data(root/origin(job)/'initial.npz')
    fb = k['fx']*k['base']
    report = {}
    for e,side in enumerate(('left','right')):
        pair = [data(p/f'final_{side}.npz') for p in paths]
        for f in pair:
            need(all(np.isfinite(v).all() for v in f.values()) and (f['z']>=0).all() and
                 np.array_equal(f['z']>0,f['alpha']>1.e-6) and (f['mass']>=0).all(),'readout')
        area = loss[e]
        record = dict(domain=summary(pair,area,fb),outside=summary(pair,~area,fb),
                      O=summary(pair,old[e],fb),H=summary(pair,area&~old[e],fb),
                      bound=bound(pair,area,states))
        record['mass'] = [components(s,f,init,area) for s,f in zip(states,pair)]
        alpha = np.minimum(*[a['alpha'] for a in pair])
        z = np.maximum(*[a['z'] for a in pair])
        for name,x,limits in [('min_alpha',alpha,[0,.01,.1,.5,.9,2]),('max_z',z,[0,5,10,30,120.01])]:
            stats = []
            # classify by the maximum Z or minimum alpha on the COMMON set only
            both = area&(pair[0]['z']>0)&(pair[1]['z']>0)
            for lo,hi in zip(limits,limits[1:]):
                item = summary(pair,both&(x>=lo)&(x<hi),fb,False)
                stats.append(dict(lo=lo,hi=hi,share=item['sum_mm']/max(1.e-9,record['domain']['sum_mm']),**item))
            need(sum(i['common'] for i in stats)==record['domain']['common'],'strata')
            record[name] = stats
        report[side] = record
    return report


def main(root,out):
    need(load(out/'identity.json')['seal']==PIN,'inventory')
    k = camera(root)
    loss,old = masks(root)
    doc = {}
    for job in ('photo','mix','group')+tuple(j for j in JOBS if j not in ('photo','mix','group')):
        rec = process(root,job,k,loss,old)
        doc[job] = rec
        p = rec['right']
        print(job,p['domain']['common'],p['domain']['mean_mm'],p['domain']['max_mm'],
              p['domain']['trim99'],p['bound']['fraction'],flush=True)
    save(out/'frames.json',doc)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
