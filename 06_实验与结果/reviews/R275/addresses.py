"""Bounds when each covered station address counts once, averaging its available lamps."""
from fractions import Fraction as Fr
from itertools import product
from tables import PAIRS, require, dump
from support import pair_switch, supply


def extreme(s,j,sign):
    """Largest sum of j values in sign * {-1,0,1} with maximum discordances."""
    n,plus,minus = s
    if sign==-1:
        plus,minus = minus,plus
    return min(j,plus)-max(0,j-(n-minus))


def corners(left,right,q=None):
    lamps = (left,right)
    for n,plus,minus in lamps:
        require(min(plus,minus)>=0 and plus+minus<=n and n>0,"margins")
    n = left[0]+right[0]
    d = sum(w-l for _,w,l in lamps)
    lo,hi = max(0,n-q) if q is not None else 0,min(left[0],right[0])
    require(lo<=hi,"intersection")
    knots = {lo,hi}
    for size,plus,minus in lamps:
        knots.update(k for k in (plus,minus,size-minus,size-plus) if lo<k<hi)
    for j in sorted(knots):
        least = 2*d-sum(extreme(v,j,1) for v in lamps)
        most = 2*d+sum(extreme(v,j,-1) for v in lamps)
        yield n-j,least,most


def ratio_range(options):
    # Each option supplies (distinct addresses, twice lower, twice upper).
    def extremes(v):
        d,x,y = [sum(k) for k in zip(*v,strict=True)]
        return Fr(x,2*d),Fr(y,2*d)
    opts = [extremes(v) for v in product(*options)]
    return min(x for x,y in opts),max(y for x,y in opts)


def caps(n,old_hit,new_hit,active):
    d = new_hit-old_hit
    w = min(n-old_hit,new_hit,(active+d)//2)
    require(0<=old_hit<=n and 0<=new_hit<=n and abs(d)<=active<=n and w>=max(0,d),"infeasible")
    return n,w,w-d


def review_cases(b):
    ss = supply(b)
    for layer in ("all","gross"):
        for k in ("one","meter"):
            values = {r["pair"]:(r["n"],r[k+"_T_only"],r[k+"_old_only"]) for r in ss
                      if r["layer"]==layer and r["pair"] in PAIRS and r["n"]}
            require(len(values)==len(PAIRS),layer)
            yield 56,"old","T",layer,k,values
    for e,m in ((53,"N"),(53,"C"),(53,"B48"),(53,"B96"),(55,"N")):
        values = {}
        for p in PAIRS:
            _,active,_,net = pair_switch(b,e,"G",m,p)
            n = b.matched(p)
            if e==55:
                x,y = (b.row(55,p,t,"flip") for t in ("G",m))
                require(int(x["new_gross"])==0 and x["gross"]==x["orig_gross"],p)
                values[p] = n,int(x["gross"])-int(y["remain_gross"]),int(y["new_gross"])
            else:
                parts = []
                for layer in ("fine","mid","gross"):
                    x,y = [b.row(e,p,t,layer) for t in ("G",m)]
                    size = int(x["n"])
                    parts.append(caps(size,size-int(x["gross"]),size-int(y["gross"]),int(y["selected"])))
                values[p] = tuple(map(sum,zip(*parts,strict=True)))
                require(values[p][0]==n and sum(values[p][1:])<=active,p,m)
            require(values[p][1]-values[p][2]==net[0],p,m)
        yield e,"G",m,"all","meter",values


def report(b):
    rows = []
    for e,a,c,layer,k,vals in review_cases(b):
        for same in (True,False):
            choices = {}
            for s in "ABC":
                q = int(b.cover[s+"_30","sgbm"]["q"]) if same else None
                choices[s] = list(corners(vals[s+"_30"],vals[s+"_270"],q))
            for scope in ("A","B","C","AB","ABC"):
                z = [choices[s] for s in scope]
                r = [v for p,v in vals.items() if p[0] in scope]
                lo,hi = ratio_range(z)
                one = [ratio_range([u]) for u in z]
                n = sum(t[0] for t in r)
                rows.append(dict(exp=e,base=a,new=c,layer=layer,metric=k,
                                 support="sameQ" if same else "free",scope=scope,
                                 records=n,unique_min=sum(u[-1][0] for u in z),
                                 unique_max=sum(u[0][0] for u in z),
                                 record_pp=100*sum(w-l for _,w,l in r)/n,
                                 address_lo_pp=float(100*lo),address_hi_pp=float(100*hi),
                                 station_lo_pp=float(100*sum(u for u,v in one)/len(z)),
                                 station_hi_pp=float(100*sum(v for u,v in one)/len(z))))
    return rows


def joint(b):
    """Joint conservative bound, T vs old/X/Z on original gross, fixed membership."""
    rows = []
    for m in ("old","X","Z"):
        endpoints = []
        for left,right in (("two","half"),("half","two")):
            values = {}
            for p in PAIRS:
                a,t = [b.row(56,p,j,"gross") for j in (m,"T")]
                n = int(a["n"])
                values[p] = caps(n,int(a[left]),int(t[right]),n)
            endpoints.append({s:list(corners(values[s+"_30"],values[s+"_270"])) for s in "ABC"})
        for scope in ("A","B","C","AB","ABC"):
            v = dict(base=m,new="T",scope=scope)
            for index,tag in enumerate(("lo","hi")):
                choices = [endpoints[index][s] for s in scope]
                v["address_"+tag+"_pp"] = float(100*ratio_range(choices)[index])
                v["station_"+tag+"_pp"] = float(100*sum(ratio_range([u])[index] for u in choices)/len(scope))
            rows.append(v)
    return rows


def run(b):
    return {"addresses.csv":dump(report(b)),"address_shift.csv":dump(joint(b))}
