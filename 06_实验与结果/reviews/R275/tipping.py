"""Joint sensitivity to missing outcomes and errors in the common reference on F."""
from tables import PAIRS, groups, require, dump, fsum
from support import SWITCHES, pair_switch


def rates(b,e,a,c,p):
    n,k,u,delta = pair_switch(b,e,a,c,p)
    x,y = [b.row(e,p,m) for m in (a,c)]
    z = b.matched(p)*(float(x["mae"])-float(y["mae"]))*1000
    return n,k,u,delta[0],z


def breaks(b):
    rows = []
    for e,a,c in SWITCHES:
        stats = {p:rates(b,e,a,c,p) for p in PAIRS}
        for label,ps in groups():
            if len(ps)==1:
                continue
            obs = [stats[p] for p in ps]
            total = sum(v[0] for v in obs)
            h = sum(v[3] for v in obs)
            un = sum(v[2] for v in obs)
            for equal in (False,True):
                w = [1/(v[0]*len(obs)) if equal else 1/total for v in obs]
                mass = lambda j:fsum(q*r[j] for q,r in zip(w,obs,strict=True))
                k,m,d,g = [mass(j) for j in (1,2,3,4)]
                require(0<=k+m<=1+1e-12,e,a,c,label)
                margin = abs(h)-un
                rows.append(dict(exp=e,base=a,new=c,group=label,weight="equal" if equal else "record",
                                 Y=total,active_F=sum(v[1] for v in obs),unseen=un,
                                 seen_net=h,tie_mean_unseen=-d/m if m else None,
                                 changes_to_erase=None if equal else max(0,(margin+1)//2),
                                 observed_contribution_mm=g,active_F_share=k,unseen_share=m,
                                 tie_gap_mm=abs(g)/m if m else None,decay_per_mm=2*k/m if m else None,
                                 tie_scan_if_zero_missing_mm=abs(g)/(2*k) if k else None))
    return rows


def run(b):
    return {"tipping.csv":dump(breaks(b))}
