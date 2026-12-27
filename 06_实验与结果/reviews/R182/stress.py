"""Secondary checks. They do not enter the E036 criteria."""
from itertools import product, combinations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import review as r
import near


def swapped(i):
    # Counterfactual G/P interchange with the same profile slots and fitted h.
    a,b,d,f = r.PARAMS[i]
    return i+{"T":0,"G":1,"P":-1}[f]


def pressure(data):
    out = []
    for (w,k),p in data.items():
        for tag in (1,2):
            peaks = [q["peak"][0][tag] for q in p["profiles"]]
            for tol,ids in near.options(peaks,range(225)):
                z = {i:r.surface(i,peaks[i][0]) for i in ids}
                y = {i:r.surface(swapped(i),peaks[i][0]) for i in ids}
                row = dict(width=w,k=k,train=8-tag,gap=tol,n=len(ids))
                pairs = []
                for i,j in combinations(ids,2):
                    a,b = near.diameter(z[i],z[j])
                    c,d = near.diameter(y[i],y[j])
                    pairs.append((i,j,a/8,b/16,c/8,d/16))
                for index,key in enumerate(("absolute","free","absolute_swap","free_swap"),start=2):
                    vals = [pair[index] for pair in pairs]
                    row[key+"_m"] = max(vals,default=0.)
                    row[key+"_gt4"] = sum(x>4 for x in vals)
                    row[key+"_gt8"] = sum(x>8 for x in vals)
                # A single common pair must work under both interpretations.
                guaranteed,i,j = max(((min(b,d),i,j) for i,j,a,b,c,d in pairs),default=(0.,None,None))
                row.update(common_pair_m=guaranteed,i=i,j=j)
                out.append(row)
    return out


def controls(data):
    # Hold the same windows for I and one fixed wrong direction at a time.
    rows = []
    for w,c in product(r.WIDTHS,r.PAIRS):
        delta = {}
        for k,m in product(r.K,range(8)):
            a,b = [r.readout(data[w,k],m,f) for f in c]
            delta[k,m] = (a["value"]-b["value"],a["valid"] and b["valid"])
        for m in range(1,8):
            ks = [k for k in r.K if delta[k,0][1] and delta[k,m][1]]
            gain = [delta[k,0][0]-delta[k,m][0] for k in ks]
            rows.append(dict(width=w,pair=c,wrong=r.MAPS[m],ks=" ".join(str(k) for k in ks),
                             correct=r.mean([delta[k,0][0] for k in ks]),
                             control=r.mean([delta[k,m][0] for k in ks]),**r.diff_counts(gain)))
    return rows


if __name__=="__main__":
    data = r.load()
    r.emit({"diagnostics.csv":pressure(data),"controls.csv":controls(data)})
