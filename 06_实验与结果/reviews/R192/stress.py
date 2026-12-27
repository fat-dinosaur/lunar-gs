"""Post hoc T vs F checks, deliberately separate from E038 criteria."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a


def completion(r):
    # Hypothetical completion of missing phase coefficients only.
    known = [r[t+"_identity"] for t in a.PH if r[t+"_identity"] is not None]
    return (min(known) if len(known)==2 else -1.,min(known,default=1.))


def cases(rows):
    lookup = a.indexed(rows)
    out = {}
    for w,b,k in product(a.WIDTHS,a.MASKS,a.K):
        t,f = [lookup[w,b,k,m] for m in "TF"]
        rt,rf = completion(t),completion(f)
        gain = [t[c]-f[c] for c in a.NAMES]
        x,e,n = gain
        r = dict(width_m=w,mask=b,k=k,tau=t["tau"],n=t["n"],eligible=t["eligible"],
                 common=int(t["identity_ok"] and f["identity_ok"]),T=t["identity"],F=f["identity"],
                 gain=x,east=e,north=n,over_east=x-e,over_north=x-n,over_best=x-max(e,n),
                 completion_lo=rt[0]-rf[1],completion_hi=rt[1]-rf[0])
        for s in a.PH:
            col = s+"_identity"
            r[s] = t[col]-f[col] if None not in (t[col],f[col]) else None
        if r["common"]:
            lo,hi = sorted([r["a"],r["b"]])
            a.require(lo-1e-14<=x<=hi+1e-14,"min difference")
        out[w,b,k] = r
    return out


def stat(title,z):
    valid = [x for x in z if x["common"]]
    d = dict(width_m=z[0]["width_m"],mask=z[0]["mask"],part=title,n=len(z),usable=len(valid),
             wins=sum(x["gain"]>0 for x in z),observed_wins=sum(x["gain"]>0 for x in valid),
             valid_mean=a.avg([x["gain"] for x in valid]),median=median(x["gain"] for x in z))
    for key in ("gain","east","north","over_east","over_north","over_best","completion_lo","completion_hi"):
        d[key] = a.avg([x[key] for x in z])
    d["margin"] = min(d["over_east"],d["over_north"])
    d["beat_both"] = sum(x["over_best"]>0 for x in valid)
    d["both_phase_win"] = sum(min(x["a"],x["b"])>0 for x in valid)
    d["completion_win_lo"] = sum(x["completion_lo"]>0 for x in z)
    d["completion_win_hi"] = sum(x["completion_hi"]>0 for x in z)
    for tag in a.PH:
        d[tag+"_on_common"] = a.avg([x[tag] for x in valid])
    return d


def segments(index):
    items = []
    for w,b in product(a.WIDTHS,a.MASKS):
        z = [index[w,b,k] for k in a.K]
        parts = dict(full=z,south=z[:7],center=z[7:8],north=z[8:],
                     first5=z[:5],middle5=z[5:10],last5=z[10:])
        for tau in sorted({x["tau"] for x in z}):
            parts[f"tau{tau}"] = [x for x in z if x["tau"]==tau]
        for length in (1,2,3):
            for j in range(16-length):
                parts[f"drop{length}_from{j-7}"] = z[:j]+z[j+length:]
        for tau in a.MASKS:
            parts["also_"+tau] = [x for x in z if x["common"] and index[w,tau,x["k"]]["common"]]
        items.extend(stat(name,v) for name,v in parts.items() if v)
    return items


def envelope(index,w,masks):
    # Per window, pick one *same* listed support for T,F and the controls.
    sets = [[index[w,b,k] for b in masks] for k in a.K if all(index[w,b,k]["common"] for b in masks)]
    a.require(sets,"no common windows")
    result = dict(n=len(sets),ks=[z[0]["k"] for z in sets])
    for op,key in ((min,"low"),(max,"high")):
        y = {term:a.avg([op(x[term] for x in z) for z in sets])
             for term in ("gain","over_east","over_north","over_best")}
        y["wins"] = sum(op(x["gain"] for x in z)>0 for z in sets)
        y["phase"] = a.avg([op(x[t] for x in z for t in a.PH) for z in sets])
        y["phase_wins"] = sum(op(x[t] for x in z for t in a.PH)>0 for z in sets)
        result[key] = y
    return result


def stress(index,parts,rows):
    out = {}
    for w,ms in ((128,("clean","guard")),(128,a.MASKS),(128,("clean",)),
                 (128,("guard",)),(64,("all","clean"))):
        out[str(w)+"_"+"_".join(ms)] = envelope(index,w,ms)
    # Find the smallest number of replacements by guard needed to fail the wrong-control criterion.
    for axis in ("east","north"):
        col = "over_"+axis
        diff = sorted((index[128,"guard",k][col]-index[128,"clean",k][col],k) for k in a.K)
        start = sum(index[128,"clean",k][col] for k in a.K)
        trail = [start+sum(d for d,_ in diff[:n]) for n in range(16)]
        j = next((i for i,v in enumerate(trail) if v<=0),None)
        out["switch_"+axis] = dict(count=j,changed=[] if j is None else [k for _,k in diff[:j]],
                                   margin=None if j is None else trail[j]/15,
                                   previous=None if j is None or j==0 else trail[j-1]/15)
    for b in ("clean","guard"):
        groups = {}
        for length in (1,2,3):
            z = [v for v in parts if v["width_m"]==128 and v["mask"]==b
                 and v["part"].startswith(f"drop{length}_")]
            record = dict(positive=sum(x["margin"]>0 for x in z),n=len(z))
            for key,op in (("min",min),("max",max)):
                v = op(z,key=lambda x:x["margin"])
                record[key] = dict(omit=v["part"],margin=v["margin"],gain=v["gain"],north=v["north"])
            groups[str(length)] = record
        out["deletion_"+b] = groups
    trained = {k:{j for j in a.K if abs(k-j)>1} for k in a.K}
    overlap = [len(u & v) for u,v in combinations(trained.values(),2)]
    out["calibration"] = dict(train_size=dict(Counter(map(len,trained.values()))),
                                   overlap=dict(Counter(overlap)),
                                   cross_inclusion=sum(j in trained[k] and k in trained[j]
                                                       for j,k in combinations(a.K,2)),
                                   tau={str(w):{str(t):[k for k in a.K if index[w,"clean",k]["tau"]==t]
                                       for t in sorted({index[w,"clean",k]["tau"] for k in a.K})}
                                       for w in a.WIDTHS})
    out["extras"] = dict(Counter(str(x["n"]-x[t+"_support"]) for x,t in product(rows,a.PH)
                                   if x[t+"_support"] is not None))
    return out


def compute(data):
    rows,_,_ = a.grid(data)
    index = cases(rows)
    parts = segments(index)
    return {"details.csv":list(index.values()),"segments.csv":parts,
            "stress.json":stress(index,parts,rows)}


if __name__=="__main__":
    a.emit(compute(a.load()))
