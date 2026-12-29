"""All exposure-wise changes on the R235 fine layer. Positive is worse for H."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import defaultdict
from math import fsum
from itertools import product
import numpy as np
from source import station, parser, check, verify, layers
from features import retrieve, strong, BITS, TABLE, REASONS, SCENARIOS

REG = ("L","band","XX","uncertain")
OTHER = ("absent","fine","mid","gross")
CLASSES = ("SS","SW","WS","WW","missing")
CUTS = ("worse_n","better_n","tie_n","H_gt1m","worse_mm","better_mm","cap100_mm","S_mm","H_mm","tail_mm")


def groups(a,b):
    absent = (a|b)&128!=0
    return np.where(absent,4,2*(~strong(a)).astype("u1")+(~strong(b)).astype("u1"))


def ledger(a,data,i):
    u,v = a.lamps[i],a.lamps[1-i]
    f = u.layer==1
    old = 1000*np.abs(u.z[f]-a.z[f])
    new = 1000*np.abs(a.hz[f]-a.z[f])
    D = new-old
    tail = np.abs(a.hz[f]-a.z[f])>1
    other = v.layer[f]
    n = len(D)
    book = [D>0,D<0,D==0,tail,np.maximum(D,0),np.maximum(-D,0),
            np.minimum(new,100)-np.minimum(old,100),old,new,D*tail]
    rows = []
    def add(field,classes,k):
        check(len(k)==n and k.min()>=0 and k.max()<len(classes),u.pair,field)
        weights = lambda w:np.bincount(k,weights=w,minlength=len(classes))
        counts = weights(None)
        hist = [weights(w) for w in book]
        check(counts.sum()==n and np.isclose(sum(hist[4])-sum(hist[5]),D.sum(),atol=.0001,rtol=1e-11),field)
        for j,label in enumerate(classes):
            r = dict(view=u.pair,field=field,cell=label,n0=n,n=int(counts[j]))
            for t,name in enumerate(CUTS):
                r[name] = int(hist[t][j]) if t<4 else float(hist[t][j])
            check(r["worse_n"]+r["better_n"]+r["tie_n"]==r["n"],field)
            check(abs((r["H_mm"]-r["S_mm"])-(r["worse_mm"]-r["better_mm"]))<1e-4,field,label)
            rows.append(finish(r))
    add("total",("all",),np.zeros(n,dtype="u1"))
    add("other",OTHER,other)
    add("branch",("fallback_F","J"),a.j[f].astype("u1"))
    add("range",("in","out"),tail.astype("u1"))
    add("region",REG,a.reg[f]-1)
    add("rows",("full_only","e49"),a.band[f].astype("u1"))
    for key in SCENARIOS:
        x,y = data[key][i,f],data[key][1-i,f]
        k = groups(x,y)
        add(key,CLASSES,k)
        if key!="main":
            continue
        add("this",REASONS,TABLE[x])
        add("partner",REASONS,TABLE[y])
        for title,labels,idx in (("reason_pair",REASONS,7*TABLE[x]+TABLE[y]),
                                  ("other_x",OTHER,5*other+k),
                                  ("region_x",REG,5*(a.reg[f]-1)+k),
                                  ("branch_x",("fallback_F","J"),5*a.j[f]+k)):
            right = REASONS if title=="reason_pair" else CLASSES
            add(title,tuple(j+"_"+h for j,h in product(labels,right)),idx)
        for name,bit in BITS.items():
            flag = ((x&bit)!=0).astype("u1")+2*((y&bit)!=0).astype("u1")
            add("has_"+name,("neither","this","partner","both","missing"),
                flag if bit==128 else np.where(k==4,4,flag))
        both = x|y
        for label,bit in (("strict",1|2|4|8),("texture",4|8),("light",1|2)):
            good = np.where(k==4,4,2*((x&bit)!=0).astype("u1")+((y&bit)!=0).astype("u1"))
            add("only_"+label,CLASSES,good)
        # Mutually exclusive union of causes over both lamps, complementary to oriented labels.
        add("either",REASONS,TABLE[both])
    return rows


def finish(r):
    d = r["worse_mm"]-r["better_mm"]
    r.update(net_mm=d,within_mm=d/r["n"] if r["n"] else None,
             contribution_mm=d/r["n0"],cap_contribution_mm=r["cap100_mm"]/r["n0"])
    return r


def macro(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["field"],r["cell"]].append(r)
    out = []
    for (field,cell),items in grouped.items():
        check(len(items)==6,field,cell)
        sumfield = lambda name:sum(x[name] for x in items)
        m = lambda name:fsum(x[name]/x["n0"] for x in items)/6
        row = dict(field=field,cell=cell,n=sumfield("n"),worse=sumfield("worse_n"),
                   better=sumfield("better_n"),tie=sumfield("tie_n"),H_gt1m=sumfield("H_gt1m"),
                   pool_weight=sumfield("n")/sumfield("n0"),weight=m("n"),plus=m("worse_mm"),
                   minus=m("better_mm"),macro_mm=m("net_mm"),tail_mm=m("tail_mm"),
                   rest_mm=m("net_mm")-m("tail_mm"),cap100_mm=m("cap100_mm"),
                   pool_mm=sumfield("net_mm")/sumfield("n0"),
                   pool_within_mm=sumfield("net_mm")/sumfield("n") if sumfield("n") else None,
                   positive_pairs=sum(r["net_mm"]>0 for r in items))
        for s in "ABC":
            row["no_"+s] = fsum(r["contribution_mm"] for r in items if r["view"][0]!=s)/4
        out.append(row)
    for field in {r["field"] for r in out}:
        for key in ("n","worse","better","tie","H_gt1m","weight","plus","minus","macro_mm",
                    "tail_mm","rest_mm","cap100_mm","pool_mm","no_A","no_B","no_C"):
            check(abs(fsum(r[key] for r in out if r["field"]==field)-out[0][key])<1e-7,field,key)
    return out


def reversal(a):
    # Deliberately post-hoc conditioning on H, solely to check interpretation.
    h = layers(a.hd,a.hz,a.dr,a.z)
    for i,u in enumerate(a.lamps):
        v = a.lamps[1-i]
        ok = u.layer>0
        for name,mask in (("original",u.layer==1),("H",ok&(h==1)),
                          ("original_H",(u.layer==1)&(h==1)),
                          ("both_original",(u.layer==1)&(v.layer==1))):
            err = lambda z:np.abs(z[mask]-a.z[mask]).mean()*1000
            yield dict(view=u.pair,rule=name,n=int(mask.sum()),S_mm=err(u.z),H_mm=err(a.hz),
                       net_mm=err(a.hz)-err(u.z))


def audit(args):
    rows,reverse = [],[]
    for s in "ABC":
        a = station(args,s)
        data = retrieve(a)
        for i in range(2):
            rows.extend(ledger(a,data,i))
        reverse.extend(reversal(a))
        del a,data
    return {"ledger.csv":rows,"macro.csv":macro(rows),"selection.csv":reverse}


if __name__=="__main__":
    args = parser().parse_args()
    verify(audit(args),args.create)
