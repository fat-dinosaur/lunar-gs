"""E014 fixed-denominator service loss. The public seal contains every method."""
from collections import Counter
from fractions import Fraction
from math import fsum, sqrt

from jackson_image.contract import METHODS, SIZES, require
from .population import (CAPS, CATEGORIES, DOMAINS, ORBITS, READOUTS, SPEC,
                         observations, references)

PAIRINGS=[(x["mask"],x["comparator"],x["candidate"]) for x in SPEC["contrasts"]]
require(PAIRINGS==[("common6","prior","gs")]+[("common",m,"p_gs") for m in
        ("prior","p_direct","p_inverse","gs","traditional","stereo")],"pairing")
PARTS=tuple(ORBITS)


def inc_total(values,mask):
    return fsum(w*v for v,w in zip(values,mask,strict=True))


def edge_vectors(e,beams,refs,domain,kind):
    """Retain b-a in metres even when one laser measurement is missing."""
    a,b=(beams[k][domain] for k in (e.a,e.b))
    x,y=refs[e.a],refs[e.b]
    ref=None if x is None or y is None else y-x
    delta=None
    if a[kind+"_full"] and b[kind+"_full"]:
        delta=tuple(v-u for u,v in zip(a[kind+"_m"],b[kind+"_m"],strict=True))
    err=None if ref is None or delta is None else tuple(v-ref*.001 for v in delta)
    return ref,delta,err


def masks(edges,beams,refs,readout):
    states=[]
    for e in edges:
        x=[edge_vectors(e,beams,refs,name,readout) for name in DOMAINS]
        require(all(r[0]==x[0][0] for r in x),"ref mismatch")
        states.append(x)
    return states


def counts(edges,flags):
    """Include exact coverage in case the value is close to one half."""
    n=sum(flags)
    if n==0:
        return (0,Fraction(0))
    by=Counter(e.denominator for e,f in zip(edges,flags,strict=True) if f)
    return n,sum(Fraction(c,d) for d,c in by.items())


def base(edges,domain):
    pred=[u is not None for r,u,z in domain]
    known=[z is not None for r,u,z in domain]
    p,pm=counts(edges,pred)
    n,m=counts(edges,known)
    total=counts(edges,[True]*len(edges))[1]
    i=[j for j,f in enumerate(known) if f]
    w=[1/edges[j].denominator for j in i]
    return dict(original=len(edges),predicted=p,available=n,original_mass=float(total),
                prediction_mass=float(pm),available_mass=float(m),rejection=float(1-pm/total),
                coverage=float(m/total),identified=m==total),i,w,m,total


def method_row(vals,w,m,total):
    absolute=[abs(x) for x in vals]
    mass=float(m)
    def avg(x):
        return inc_total(x,w)/mass if mass else None
    out=dict(bias_m=avg(vals),mae_m=avg(absolute),
             rmse_m=sqrt(avg([x*x for x in vals])) if mass else None)
    for cap in CAPS:
        priced=inc_total([min(x,cap) for x in absolute],w)
        out["observed"+str(cap)]=priced/float(total)
        out["service"+str(cap)]=(priced+cap*float(total-m))/float(total)
    return out


def gain(benchmark,candidate,w,m,cap):
    """Contributions retain the original weights, also within each orbit."""
    z=[min(abs(b),cap)-min(abs(a),cap) for b,a in zip(benchmark,candidate,strict=True)]
    raw=[abs(b)-abs(a) for b,a in zip(benchmark,candidate,strict=True)]
    positive=inc_total([max(0.,x) for x in z],w)
    negative=inc_total([min(0.,x) for x in z],w)
    net=inc_total(z,w)
    ab=inc_total([abs(x) for x in z],w)
    change=inc_total([abs(b-a) for b,a in zip(benchmark,candidate,strict=True)],w)
    return dict(net_m=net,positive_m=positive,negative_m=negative,
                absolute_contribution_m=ab,conditional_absolute_m=(ab/float(m) if m else None),
                conditional_raw_m=inc_total(raw,w)/float(m) if m else None,
                conditional_prediction_difference_m=change/float(m) if m else None,
                cancellation=(1-abs(net)/ab if ab else None))


def flag(coverage,gains,masses,sign=1):
    require(len(gains)==len(masses)==16,"orbit count")
    g=fsum(gains)
    loo=[fsum(gains[:k]+gains[k+1:])*16/15 for k in range(16)]
    return dict(net_m=g,coverage=float(coverage),orbits=sum(x>0 for x in masses),
                leave_one_min_m=min(loo),leave_one_max_m=max(loo),
                leave_one_m=loo,orbit_gain_m=[x*16 for x in gains],
                orbit_coverage=[float(x*16) for x in masses],
                passes=bool(coverage>=Fraction(1,2) and min(masses)>0 and
                            sign*g>.010 and min(sign*x for x in loo)>0))


def comparisons(edges,data,i,w,m,pair):
    name,b,a=pair
    u,v=METHODS.index(b),METHODS.index(a)
    bench=[data[j][2][u] for j in i]
    cand=[data[j][2][v] for j in i]
    groups={o:[] for o in ORBITS}
    for t,j in enumerate(i):
        groups[edges[j].orbit].append(t)
    masses=[sum((edges[i[t]].weight for t in ids),Fraction()) for ids in groups.values()]
    require(sum(masses)==m,"available orbit weights")
    result={}
    for cap in CAPS:
        full=gain(bench,cand,w,m,cap)
        gap=float((1-m)*cap)
        gains=[fsum(w[t]*(min(abs(bench[t]),cap)-min(abs(cand[t]),cap)) for t in ids)
               for ids in groups.values()]
        require(abs(fsum(gains)-full["net_m"])<1.e-12,"stratum decomposition")
        summary=dict(**full,potential_low_m=full["net_m"]-gap,
                     potential_high_m=full["net_m"]+gap)
        if cap==5:
            check=flag(m,gains,masses)
            summary.update(check)
            summary["reverse_passes"]=flag(m,gains,masses,-1)["passes"]
        result[str(cap)]=summary
    return result


def transition(edges,states,domain_idx,idx):
    flags=[v[domain_idx][idx] is not None and v[1][idx] is None for v in states]
    require(not any(v[1][idx] is not None and v[domain_idx][idx] is None
                    for v in states),"lost nesting on edges")
    n,m=counts(edges,flags)
    return n,float(m)


def score(rows,records,extension):
    require(type(extension) is bool,"wrong gate flag")
    points,eligible,order,edges=observations(rows)
    refs,why=references(order,eligible,records)
    trial_index={}
    strata=[]
    reports={}
    beam_support={}
    for o in (None,*ORBITS):
        sub=[x for x in points.values() if o is None or int(x["key"].split("/")[0])==o]
        beam_support[str(o or "all")]=dict(total=len(sub),**{
            d+"_"+r:sum(x[d][r+"_full"] for x in sub) for d in DOMAINS for r in READOUTS})
    for tag in CATEGORIES:
        selected=[e for e in edges if e.kind==tag]
        parts={orb:[] for orb in ORBITS}
        for j,e in enumerate(selected):
            parts[e.orbit].append(j)
        for readout in READOUTS:
            states=masks(selected,points,refs,readout)
            if readout=="disc":
                for e,x in zip(selected,states,strict=True):
                    y,u,z=x[0]
                    trial_index[e]=dict(kind=tag,window=e.window,a=e.a,b=e.b,
                        weight_denominator=e.denominator,reference_mm=y,pred6=int(u is not None),
                        pred10=int(x[1][1] is not None),valid6=int(z is not None),
                        valid10=int(x[1][2] is not None),prior_error_m=z[2] if z else None,
                        gs_error_m=z[3] if z else None)
            obj={}
            for orb,indices in [(None,list(range(len(selected)))),*parts.items()]:
                covers=[selected[j] for j in indices]
                subset=[states[j] for j in indices]
                p,lost=transition(covers,subset,0,1)
                n,unknown=transition(covers,subset,0,2)
                for k,domain in enumerate(DOMAINS):
                    values=[s[k] for s in subset]
                    stats,valid,w,m,total=base(covers,values)
                    require(total==(1 if orb is None else Fraction(1,16)),"orbit weights")
                    d={}
                    for col,method in enumerate(METHODS[:SIZES[domain]]):
                        v=[values[j][2][col] for j in valid]
                        d[method]=method_row(v,w,m,total)
                        if orb is not None:
                            strata.append(dict(kind=tag,readout=readout,orbit=orb,mask=domain,
                                method=method,**stats,**d[method],predicted_loss=p,
                                predicted_drop_mass=lost,available_loss=n,available_drop_mass=unknown))
                    if orb is not None:
                        continue
                    pairs={}
                    for pair in PAIRINGS:
                        if pair[0]!=domain:
                            continue
                        _,b,a=pair
                        z=comparisons(covers,values,valid,w,m,pair)
                        for c in CAPS:
                            require(abs(d[b]["service"+str(c)]-d[a]["service"+str(c)]
                                        -z[str(c)]["net_m"])<1.e-11,"missingness did not cancel")
                        pairs[b+"_vs_"+a]=z
                    obj[domain]=dict(**stats,methods=d,pairs=pairs)
                if orb is None:
                    obj["loss_to_common"]=dict(predicted=p,predicted_mass=lost,
                                               available=n,available_mass=unknown)
            reports[tag+"_"+readout]=obj
    primary=reports["same_disc"]["common6"]["pairs"]["prior_vs_gs"]["5"]
    secondary=reports["same_disc"]["common"]["pairs"]
    flags={k:v["5"]["passes"] for k,v in secondary.items()}
    trials=[trial_index[e] for e in edges]
    summary=dict(site=SPEC["location"],id="E014",rows=len(trials),independent=False,
                 statuses=dict(Counter(r["result"]["status"] for r in rows)),
                 reference_reasons=why,beam_support=beam_support,groups=reports,
                 primary=primary,secondary=dict(extension=extension,flags=flags,
                 all_pass=extension and len(flags)==6 and all(flags.values())))
    return trials,summary,strata
