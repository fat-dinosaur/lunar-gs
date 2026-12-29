"""Pair by station, row and column, never by packed position. Disparities in pixels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import namedtuple
import numpy as np
from source import check, parser, station, verify
from features import SCENARIOS, retrieve
from ledger import groups, CLASSES

Pair = namedtuple("Pair","region layer30 layer270 d30 d270 ref pc30 pc270 c30 c270 view")
LEVELS = ("all","both","only30","only270","neither")
STATS = ("neg","zero","pos","mean","sd","p05","p25","p50","p75","p95",
         "abs_mean","abs_p50","abs_p95","abs_gt1","abs_gt2")


def joined(a):
    data = retrieve(a)
    l,r = a.lamps
    rows = []
    for mark,keep in (("all",a.reg>0),("L",a.reg==1),("band",a.reg==2),("wide",a.reg<=2),
                      ("XX",a.reg==3),("uncertain",a.reg==4)):
        g = keep&a.band
        u,v = g&(l.layer>0),g&(r.layer>0)
        i,j = g&(l.layer==1),g&(r.layer==1)
        rows.append(dict(site=a.s,terrain=mark,Q=g.sum(),valid30=u.sum(),valid270=v.sum(),
                         valid_both=(u&v).sum(),valid_any=(u|v).sum(),fine30=i.sum(),fine270=j.sum(),
                         fine_both=(i&j).sum(),fine_any=(i|j).sum(),fine30_no270=(i&~v).sum(),
                         fine270_no30=(j&~u).sum(),skip30=((l.code%4!=0)&u).sum(),
                         skip270=((r.code%4!=0)&v).sum()))
    z = a.band&(l.layer>0)&(r.layer>0)
    view = np.column_stack([groups(f[0,z],f[1,z]) for f in data.values()])
    return Pair(*(v[z] for v in (a.reg,l.layer,r.layer,l.d,r.d,a.dr,l.pc,r.pc,l.code,r.code)),view),rows


def pearson(x,y):
    if x.size<2:
        return None
    x,y = x-x.mean(),y-y.mean()
    norm = np.sqrt(np.sum(x*x)*np.sum(y*y))
    return np.sum(x*y)/norm if norm>0 else None


def stats(x):
    if not x.size:
        return dict.fromkeys(STATS)
    a = np.abs(x)
    values = [(x<0).sum(),(x==0).sum(),(x>0).sum(),x.mean(),x.std(),
              *np.quantile(x,[.05,.25,.5,.75,.95]),a.mean(),*np.quantile(a,[.5,.95]),
              (a>1).sum(),(a>2).sum()]
    return dict(zip(STATS,values,strict=True))


def relation(row,q,diffs):
    i,j,d,e,p,t = q
    r,a,c = diffs
    check(np.all(np.abs(a-(r+c))<2e-12) and np.all(np.abs(c)<1.60000001),"sum rule")
    shrink = np.abs(a)<np.abs(r)
    loss0 = np.abs(i)+np.abs(j)
    loss1 = np.abs(p)+np.abs(t)
    worse = (np.abs(p)>np.abs(i))&(np.abs(t)>np.abs(j))
    better = (np.abs(p)<np.abs(i))&(np.abs(t)<np.abs(j))
    same = (i*j>0)
    out = dict(row,shrunk=shrink.sum(),expanded=(np.abs(a)>np.abs(r)).sum(),
               shrunk_sum_worse=(shrink&(loss1>loss0)).sum(),
               shrunk_both_worse=(shrink&worse).sum(),shrunk_both_better=(shrink&better).sum(),
               expanded_both_better=((np.abs(a)>np.abs(r))&better).sum(),
               zero_orig=(r==0).sum(),orig_same_sign=same.sum(),pc_same_sign=(p*t>0).sum(),
               pc_same_gt_half=((p*t>0)&(np.abs(p)>.5)&(np.abs(t)>.5)).sum(),
               pc_close_both_bad=((np.abs(a)<=.25)&(np.abs(p)>1)&(np.abs(t)>1)).sum())
    for name,v in (("raw30",i),("raw270",j),("pc30",p),("pc270",t),("move30",d),
                   ("move270",e),("common0",(i+j)/2),("common1",(p+t)/2)):
        out[name+"_bias"] = v.mean() if i.size else None
        out[name+"_mae"] = np.abs(v).mean() if i.size else None
    for name,x,y in (("initial",i,j),("final",p,t),("rawdiff_pc",r,a),("rawdiff_step",r,c),
                     ("rawdiff_raw30",r,i),("rawdiff_raw270",r,j),("pcdiff_raw30",a,i),
                     ("pcdiff_raw270",a,j),("stepdiff_raw30",c,i),("stepdiff_raw270",c,j),
                     ("move30_raw30",d,i),("move270_raw270",e,j)):
        out["rho_"+name] = pearson(x,y)
    return out


def probes(b):
    dom = {"all":b.region>0,"L":b.region==1,"band":b.region==2,"wide":b.region<=2,
           "XX":b.region==3,"uncertain":b.region==4}
    i,j = b.layer30==1,b.layer270==1
    by_layer = dict(zip(LEVELS,(dom["all"],i&j,i&~j,~i&j,~i&~j),strict=True))
    for t in dom:
        for layer in ("all","both","only30","only270","neither"):
            for state in ("any","SS","SW","WS","WW","missing"):
                if t not in ("all","L") and (layer not in ("all","both") or state not in ("any","SS")):
                    continue
                which = dom[t]&by_layer[layer]
                if state!="any":
                    which &= b.view[:,0]==CLASSES.index(state)
                yield (t,"main",layer,state,"all"),which
        if t not in ("all","L"):
            continue
        for m,name in enumerate(SCENARIOS[1:],1):
            yield (t,name,"both","SS","all"),dom[t]&i&j&(b.view[:,m]==0)
        mask = dom[t]&i&j&(b.view[:,0]==0)
        gap = b.d30-b.d270
        a,d = b.d30-b.ref,b.d270-b.ref
        for sel,condition in (
                ("raw_neg",gap<0),("raw_zero",gap==0),("raw_pos",gap>0),
                ("same",a*d>0),("opposite",a*d<0),("zero",a*d==0),
                ("small",np.maximum(np.abs(a),np.abs(d))<=.5),
                ("large",np.maximum(np.abs(a),np.abs(d))>.5),
                ("fit",(b.c30%4==0)&(b.c270%4==0)),
                ("skip",(b.c30%4!=0)|(b.c270%4!=0))):
            yield (t,"main","both","SS",sel),mask&condition


def measure(site,b,dist,rel):
    for (terrain,scenario,layer,state,condition),v in probes(b):
        row = dict(site=site,terrain=terrain,scenario=scenario,layer=layer,state=state,
                   condition=condition,n=int(v.sum()))
        i,j,x,y,z = [w[v] for w in (b.d30,b.d270,b.pc30,b.pc270,b.ref)]
        if layer=="both":
            check(np.all(np.abs(i-j)<=2) and np.all(np.abs(x-y)<3.60000001),row)
        # Subtract the original depth-free disparities directly for exact sign/tie counts.
        diffs = (i-j,x-y,(x-i)-(y-j))
        for kind,vals in zip(("original","PC7","step"),diffs,strict=True):
            dist.append(dict(row,kind=kind,**stats(vals)))
        rel.append(relation(row,(i-z,j-z,x-i,y-j,x-z,y-z),diffs))


def audit(args):
    blocks,domain,dist,rel = [],[],[],[]
    for s in "ABC":
        a = station(args,s)
        b,d = joined(a)
        del a
        measure(s,b,dist,rel)
        blocks.append(b)
        domain.extend(d)
    b = Pair(*(np.concatenate(col) for col in zip(*blocks,strict=True)))
    del blocks
    measure("ABC",b,dist,rel)
    return {"paired_domain.csv":domain,"differences.csv":dist,"relations.csv":rel}


if __name__=="__main__":
    args = parser().parse_args()
    verify(audit(args),args.create)
