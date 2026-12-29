"""Full Q / E042 and six-band E051 checks. Does not read R235 or E051 scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from source import station, parser, check, verify


def summarize(a):
    rows,bridge = [],[]
    fine = [l.layer==1 for l in a.lamps]
    u,v = fine
    overlap = dict(station=a.s,Q=len(a.idx),fine30=int(u.sum()),fine270=int(v.sum()),
                   either=int((u|v).sum()),both=int((u&v).sum()),only30=int((u&~v).sum()),
                   only270=int((v&~u).sum()),band_Q=int(a.band.sum()),
                   band_fine_both=int((a.band&u&v).sum()))
    for j,l in enumerate(a.lamps):
        for name,mask in (("all",l.layer>0),("fine",fine[j]),("mid",l.layer==2),
                          ("gross",l.layer==3),("both",u&v),("only",fine[j]&~fine[1-j])):
            n = mask.sum()
            truth,ref = a.z[mask],a.dr[mask]
            h,init = np.abs(a.hz[mask]-truth),np.abs(l.z[mask]-truth)
            check(n>0 and np.isfinite(h+init).all(),l.pair,name)
            r = dict(view=l.pair,start=name,n=n,J=np.count_nonzero(a.j[mask]),
                     D_mm=(h-init).mean()*1000)
            for tag,m,d in (("S",init,l.d),("H",h,a.hd)):
                values = 1000*m
                r.update({tag+"_mae_mm":values.mean(),tag+"_median_mm":np.median(values),
                          tag+"_p95_mm":np.quantile(values,.95),tag+"_gt1m":(m>1).sum(),
                          tag+"_le100mm":(m<=.1).sum(),tag+"_le1px":(np.abs(d[mask]-ref)<=1).sum()})
            rows.append(r)
            live = a.band&mask
            err = np.abs(l.zpc[live]-a.z[live])
            check(np.isfinite(err).all(),name,"pc depths")
            bridge.append(dict(view=l.pair,start=name,n=err.size,skip=np.count_nonzero(l.code[live]%4),
                               not_moved=(l.pc[live]==l.d[live]).sum(),limit=(l.code[live]>=4).sum(),
                               pc_mae_mm=err.mean()*1000,pc_gt1m=(err>1).sum(),pc_le20=(err<=.02).sum(),
                               raw42_mm=1000*np.abs(l.z[live]-a.z[live]).mean(),
                               H_mm=1000*np.abs(a.hz[live]-a.z[live]).mean()))
    return rows,bridge,overlap


if __name__=="__main__":
    args = parser().parse_args()
    tables = dict.fromkeys(("baseline.csv","bridge.csv","overlap.csv"))
    tables = {k:[] for k in tables}
    for site in "ABC":
        rows,pc,counts = summarize(station(args,site))
        tables["baseline.csv"].extend(rows)
        tables["bridge.csv"].extend(pc)
        tables["overlap.csv"].append(counts)
        print(site,counts)
    for k in ("all","fine","both","only"):
        rows = [r for r in tables["baseline.csv"] if r["start"]==k]
        print(k,sum(r["n"] for r in rows),*[np.mean([r[field] for r in rows])
              for field in ("S_mae_mm","H_mae_mm","D_mm")])
    verify(tables,args.create)
