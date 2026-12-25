"""Frozen beam-pair estimates. Full targets never allow a missing numerator."""
from collections import Counter
from fractions import Fraction
from math import fsum, sqrt

from population import (METHODS, ORBITS, CONTROLS, DOMAINS, layout, collect, check_reference,
                        require)


def estimate(edge, heights):
    a,b=heights[edge.a],heights[edge.b]
    return None if None in (a,b) else b-a


def residuals(edges, pred, reference):
    for e in edges:
        ref=estimate(e,reference)
        deltas={m:estimate(e,pred[m]) for m in METHODS}
        require(len({z is None for z in deltas.values()})==1,"method-specific edge mask")
        observed=ref is not None
        delivered=deltas["gs"] is not None
        err={m:z-ref if delivered and observed else None for m,z in deltas.items()}
        yield e,ref,deltas,err


def group(rows):
    mass=sum((e.mass for e,*_ in rows),Fraction(0))
    supported=[r for r in rows if r[2]["gs"] is not None]
    complete=[r for r in supported if r[1] is not None]
    ok=len(complete)==len(rows) and len(rows)>0
    valid=sum((e.mass for e,*_ in complete),Fraction(0))
    delivered=sum((e.mass for e,*_ in supported),Fraction(0))
    stat=dict(n=len(rows),eligible=len(supported),evaluated=len(complete),
              mass=float(mass), delivered_mass=float(delivered), evaluated_mass=float(valid),
              coverage=float(valid/mass) if mass else None,
              planned_sites=len({r[0].site for r in rows}),
              active_sites=len({r[0].site for r in complete}),
              planned_groups=len({r[0].group for r in rows}),
              active_groups=len({r[0].group for r in complete}),
              complete=ok)
    def get_stat(m):
        if not valid:
            return dict(mae_m=None,bias_m=None,rmse_m=None)
        w=[(float(e.mass/valid),err[m]) for e,_,_,err in complete]
        return dict(mae_m=fsum(x*abs(y) for x,y in w),bias_m=fsum(x*y for x,y in w),
                    rmse_m=sqrt(fsum(x*y*y for x,y in w)))
    condition={m:get_stat(m) for m in METHODS}
    def gap(m):
        if not valid:
            return None
        value=fsum(float(e.mass/valid)*(abs(err[m])-abs(err["gs"])) for e,_,_,err in complete)
        require(abs(value-(condition[m]["mae_m"]-condition["gs"]["mae_m"]))<=1.e-8,"reduction mismatch")
        return value
    gain={m:gap(m) for m in CONTROLS}
    stat["conditional"]=dict(methods=condition,gain_m=gain)
    stat["full"]=stat["conditional"] if ok else None
    stat["retained_contribution_m"]={m:fsum(float(e.mass)*(abs(z[m])-abs(z["gs"]))
                                   for e,_,_,z in complete) for m in CONTROLS}
    return stat


def breakdown(rows):
    out=group(rows)
    by={o:group([r for r in rows if r[0].orbit==o]) for o in ORBITS}
    require(out["mass"]==1. and all(v["mass"]==.125 for v in by.values()),"frozen weights")
    def average(active):
        if not all(v["evaluated"] for v in active):
            return None
        return {m:fsum(v["conditional"]["gain_m"][m] for v in active)/len(active)
                for m in CONTROLS}
    out["by_orbit"]=by
    out["conditional_equal_orbit_gain_m"]=average(list(by.values()))
    out["omit_one"]={}
    for o in ORBITS:
        keep=[v for t,v in by.items() if t!=o]
        a=average(keep)
        out["omit_one"][o]=dict(conditional_equal_orbit_gain_m=a,
                                 full_gain_m=a if all(v["complete"] for v in keep) else None)
    if out["complete"]:
        for m,x in out["conditional_equal_orbit_gain_m"].items():
            require(abs(out["full"]["gain_m"][m]-x)<1.e-9,"orbit normalization")
    return out


def diagnostic(rows):
    cells={}
    for name,tag in (("angle",lambda e:str(e.angle)), ("spot_pair",lambda e:f"{e.i}-{e.j}")):
        bins={}
        for r in rows:
            bins.setdefault(tag(r[0]),[]).append(r)
        cells[name]={}
        for k,t in bins.items():
            g=group(t)
            cells[name][k]={a:g[a] for a in ("n","mass","evaluated","evaluated_mass",
                                  "active_groups","active_sites","complete","retained_contribution_m")}
    return cells


def trials(rows):
    for i,(e,y,z,err) in enumerate(rows,1):
        # Six error columns share exactly one recorded support and one measured difference.
        yield dict(id=f"{e.kind}_{i:04d}",orbit=e.orbit,site=e.site,a=e.a,b=e.b,bin15=e.angle,
                   inv_weight=e.inv,reference_delta_m=y,delivered=z["gs"] is not None,
                   **{m+"_error_m":err[m] for m in METHODS})


def summaries(views,ref,states,records):
    _,sites,_,edges=layout()
    agg,export={},[]
    for kind in ("same","cross"):
        selected=[e for e in edges if e.kind==kind]
        spec={}
        for d in DOMAINS:
            rows=list(residuals(selected,views[d],ref))
            s=breakdown(rows)
            if d=="common_disc":
                export.extend(trials(rows))
                s["bins"]=diagnostic(rows)
                spec[d]=s
            else:
                spec[d]={k:v for k,v in s.items() if k not in ("by_orbit","omit_one")}
        agg[kind]=spec
    require(len(export)==2579,"all original edges")
    n={m:sum(x is not None for x in q["gs"].values()) for m,q in views.items()}
    overall=agg["same"]["common_disc"]
    status="complete" if overall["complete"] else "incomplete"
    output=dict(id="E008",end_point=status,sites=len(sites),frames=612,beams=len(records),
                statuses=dict(Counter(states.values())),supports=n,
                missing=dict(Counter(flag for r in records for flag in r["flags"])),
                reference_available=sum(v is not None for v in ref.values()),
                edges=agg,positive_gain="favours_gs",primary_control="inverse")
    return export,output


def score(rows,records):
    views,flags,states=collect(rows)
    y=check_reference(flags,records)
    return summaries(views,y,states,records)
