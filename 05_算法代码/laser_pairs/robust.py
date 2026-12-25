"""E008. Registered uncertainty scenarios for the 696 noninterchangeable same-frame edges."""
from fractions import Fraction
from math import fsum, nextafter, inf, isfinite
import sys
from population import ROOT, layout, require, CONTROLS, encode, read, sha, METHODS
from contrasts import residuals

THEORY=ROOT/"01_基础知识"
sys.path[:0]=[str(THEORY/k) for k in ("double_difference","edge_bounds","bundle_bias")]
import bounds as missing
import channel
import double_difference as dd


def clean(x):
    if isinstance(x,dict):
        return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [clean(v) for v in x]
    if isinstance(x,Fraction):
        return float(x)
    return x


def out(x,side):
    v=float(x)
    return nextafter(v,inf*side) if side*(Fraction.from_float(v)-x)<0 else v


def channel_sensitivity(v,y):
    """Study the identified additive contribution without renormalising its mass.

    Dummy terms for unmeasured edges are identically zero for all biases.
    They retain the design weights without imputing either elevation.
    """
    pairs=[e for e in layout()[-1] if e.kind=="same"]
    z=[]
    h=0
    for e,_,_,r in residuals(pairs,v,y):
        a,b=r["gs"],r["inverse"]
        if a is None:
            a=b=0.
        else:
            h+=e.mass
        z.append(channel.Edge(e.group,e.a,e.b,e.i,e.j,a,b,e.mass))
    if not h:
        return dict(scope="no_common",coverage=0.)
    p=channel.Problem(z)
    result={}
    for width in ("0.5","1"):
        r={}
        for mode in ("fixed","frame","edge"):
            o=p.bounds(width,mode)
            r[mode]=dict(outer_m=[out(o.lower,-1),out(o.upper,1)],
                         witnessed_m=[float(o.low),float(o.high)],exact=o.exact,
                         strict_sign={"A":"gs","B":"inverse","undecided":"undecided"}[o.sign])
        result[width]=r
    return dict(scope="complete" if h==1 else "retained_contribution", coverage=float(h),
                gain_m=float(p.nominal), bounds=result, critical_m=clean(p.critical()))


def sensitivity(views,y,summary):
    v=views["common_disc"]
    same=summary["edges"]["same"]["common_disc"]
    c=channel_sensitivity(v,y)
    if c["coverage"]:
        require(abs(c["coverage"]-same["evaluated_mass"])<1.e-10 and
                abs(c["gain_m"]-same["retained_contribution_m"]["inverse"])<1.e-8,"bias mismatch")
    elif same["evaluated"]:
        raise ValueError("registration mismatch")
    # Keep full EB01 and DD01 for a single predesignated contrast; all controls share support.
    all_risks={}
    for k in CONTROLS:
        q=missing.edge_bounds(v[k],v["gs"],y)
        cap=q["all"]["caps"]
        if same["complete"]:
            for cutoff in (1,5,20):
                direct=fsum(float(e.mass)*(min(cutoff,abs(r[k]))-min(cutoff,abs(r["gs"])))
                            for e,_,_,r in residuals([x for x in layout()[-1] if x.kind=="same"],v,y))
                a=cap[str(cutoff)]["service"]["identified_gain"]
                require(a is not None and abs(a-direct)<1.e-8,"loss bound mismatch")
        all_risks[k]=q if k=="inverse" else q["all"]
    invariant=dd.score(v,y)
    return dict(channel=c, contamination=all_risks, closure=invariant)
