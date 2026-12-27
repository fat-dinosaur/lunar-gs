"""Evaluate the R201 two-phase rules. Store main scores, sensitivity and decisions."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import theory as t
import render as r

MODES = ("raw","matched","wrong")
OUTCOMES = ("truth","false_same","false_split","mixed","reject")


def score(Y):
    """shape ... x anchor x 2. Correlation is undefined for a constant."""
    centered = Y-np.mean(Y,axis=-2,keepdims=True)
    v = np.mean(centered**2,axis=-2)
    cov = np.mean(centered[...,0]*centered[...,1],axis=-1)
    den = np.sqrt(v[...,0]*v[...,1])
    rms = np.sqrt(v)
    valid = np.min(rms,axis=-1)>=t.RMS
    numerically_nonconstant = np.min(rms,axis=-1)>1e-14
    corr = np.divide(cov,den,out=np.full_like(den,np.nan),where=numerically_nonconstant)
    return corr,rms,valid


def phase_scores(images):
    X,Z = score(images[...,:49,:]),score(images[...,49:,:])
    return tuple(np.stack((a,b)) for a,b in zip(X,Z,strict=True))


def choose(c,v,h):
    picks = [int(np.argmax(np.where(mask,values,-np.inf))) if np.any(mask) else None
             for values,mask in zip(c,v,strict=True)]
    hits = np.all(v & (c>=t.LIMIT),axis=0)
    a,b = picks
    gap = None
    reason = "accept"
    outcome = "reject"
    if None in picks:
        reason = "no_training"
    else:
        # Avoid rounding a boundary value 4 m upward by subtracting shifted heights.
        gap = float(np.max(np.abs(h[a]-h[b]))) if 1 in picks else float(abs(r.OFFSET[a]-r.OFFSET[b]))
        if not v[1,a] or not v[0,b]:
            reason = "no_transfer"
        elif not (hits[a] and hits[b]):
            reason = "score"
        elif gap>4:
            reason = "surface"
        elif a==b==0:
            outcome = "truth"
        elif a==b:
            outcome = "false_same"
        elif 0 in picks:
            outcome = "mixed"
        else:
            outcome = "false_split"
    tags = [r.CAND[i] if i is not None else "-" for i in picks]
    return dict(a=tags[0],b=tags[1],max_m=gap,outcome=outcome,reason=reason,
                true_eligible=int(v[:,0].all()),true_hit=int(hits[0]),
                false_hit=int(hits[1:].any()),both_hit=int(hits[0] and hits[1:].any()),
                any_hit=int(hits.any())),hits


def summarize(z):
    out = dict(n=len(z))
    out.update({k:sum(x[k] for x in z) for k in
               ("true_eligible","true_hit","false_hit","both_hit","any_hit")})
    out.update({k:sum(x["outcome"]==k for x in z) for k in OUTCOMES})
    out.update({k:sum(x["reason"]==k for x in z) for k in
               ("no_training","no_transfer","score","surface")})
    out.update(false_despite_true=sum(x["true_hit"] and x["outcome"].startswith("false") for x in z),
               rejected_despite_true=sum(x["true_hit"] and x["outcome"]=="reject" for x in z))
    t.require(sum(out[k] for k in OUTCOMES)==len(z),"denominator")
    return out


def summaries(rows):
    data = {}
    for mode in MODES:
        sel = [x for x in rows if x["mode"]==mode]
        data[mode] = summarize(sel)
        for name,keys in (("law",t.LAWS),("material",r.MATERIAL)):
            for val in keys:
                data[f"{mode}_{val}"] = summarize([x for x in sel if x[name]==val])
        for law,mat in product(t.LAWS,r.MATERIAL):
            z = [x for x in sel if x["law"]==law and x["material"]==mat]
            data[f"{mode}_{law}_{mat}"] = summarize(z)
    return data


def fmt(x):
    return format(float(x),".13g") if np.isfinite(x) else ""


def run():
    all_scores,decisions,changes = [],{n:[] for n in (3,5,1)},[]
    stress = {n:Counter() for n in (5,1)}
    worst = 0.
    for j,ratio in product(range(12),t.RATIOS):
        params = r.scene(j,ratio)
        saved = {}
        for n in decisions:
            y,h,err = r.render(params,n)
            worst = max(worst,err)
            scores,rms,ok = phase_scores(y)
            saved[n] = scores,rms,ok
            t.require(np.max(rms[:,1,:,0,0,:])<1e-14,"uniform corrected truth")
            if n!=3:
                q = stress[n]
                c0,s0,v0 = saved[3]
                q["rms_error_max"] = max(q["rms_error_max"],float(np.max(abs(s0-rms))))
                common = v0 & ok
                q["eligible_r_error_max"] = max(q["eligible_r_error_max"],
                                               float(np.max(abs(c0[common]-scores[common]))))
                q["phase_eligibility_changes"] += int(np.sum(v0!=ok))
                q["candidate_hit_changes"] += int(np.sum(np.all(v0 & (c0>=t.LIMIT),axis=0)!=
                                                          np.all(ok & (scores>=t.LIMIT),axis=0)))
            for m,l,u in product(range(3),range(3),range(4)):
                key = dict(j=j,ratio=f"{ratio[0]}_{ratio[1]}",law=t.LAWS[l],
                           material=r.MATERIAL[u],mode=MODES[m])
                c,v,s = scores[:,m,l,u],ok[:,m,l,u],rms[:,m,l,u]
                row,hits = choose(c,v,h)
                decisions[n].append(dict(**key,**row))
                if n==3:
                    for i,name in enumerate(r.CAND):
                        a = dict(**key,candidate=name)
                        for k,tag in enumerate(("a","b")):
                            a.update({tag+"_rms1":fmt(s[k,i,0]),tag+"_rms2":fmt(s[k,i,1]),
                                      tag+"_rho":fmt(c[k,i]),tag+"_ok":int(v[k,i])})
                        all_scores.append(dict(**a,hit=int(hits[i])))
                else:
                    ref = decisions[3][len(decisions[n])-1]
                    for flag,fields in (("selection",("a","b")),("outcome",("outcome",)),
                                        ("reason",("reason",)),("true_hit",("true_hit",))):
                        stress[n][flag+"_changes"] += int(any(row[k]!=ref[k] for k in fields))
                    if any(row[k]!=ref[k] for k in row if k!="max_m"):
                        changes.append(dict(**key,n=n,**{"base_"+k:ref[k] for k in row},
                                            **{"other_"+k:x for k,x in row.items()}))
    main = decisions[3]
    t.require(len(main)==1296 and len(all_scores)==6480,"missing conditions")
    t.require(stress[5]["eligible_r_error_max"]<1e-7,"check quadrature")
    summary = summaries(main)
    check = dict(max_inverse_residual_m=worst,alternative={str(n):dict(**stress[n],
                 counts={m:summarize([q for q in decisions[n] if q["mode"]==m]) for m in MODES})
                  for n in (5,1)})
    files = {"scores.csv":all_scores,"decision.csv":main,"summary.json":summary,"stress.json":check}
    if changes:
        files["switches.csv"] = changes
    return files


if __name__=="__main__":
    t.emit(run())
