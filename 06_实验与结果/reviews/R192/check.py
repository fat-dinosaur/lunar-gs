"""Read E038 author tables only here. No import from upstream implementations."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a

RECORD = a.TOP/"records/E038"
SPEC = a.TOP/"protocols/E038.json"


def rebuild(data,rows,support):
    spec = json.loads(SPEC.read_bytes())
    out = dict(base_predictions=len(data)*8,controls=sum(2*x["extras"] for x in support if x["mask"]=="all"),
               grid_locations=sum(x["n"] for x in support if x["mask"]=="all"),
               independent=spec["independent"],products=spec["roles"]["evaluation"],
               split=spec["split"],windows=len(a.K))
    for w in a.WIDTHS:
        z = [data[w,k] for k in a.K]
        by = dict(old_error=float(max(x["old_error"] for x in z)),
                  spacing=[min(x["spacing"][j] for x in z) for j in range(2)])
        for mask in a.MASKS:
            kept = [r for r in support if r["width_m"]==w and r["mask"]==mask]
            size = [x["n"] for x in kept]
            methods,pairs = {},{}
            for m in a.MODELS:
                r = [x for x in rows if (x["width_m"],x["method"],x["mask"])==(w,m,mask)]
                valid = [x["identity"] for x in r if x["identity_ok"]]
                methods[m] = dict(all=a.avg([x["identity"] for x in r]),
                                  tested=len(valid),valid=a.avg(valid),
                                  old=sum(x["old_witness"] for x in r),
                                  nonzero=sum(bool(x[t+"_amplitude"]) for x in r for t in a.PH),
                                  control_eligible=sum(all(x[t+"_"+tag] is not None for tag in
                                                           ("orig","flat","flip")) for t in a.PH for x in r),
                                  beats=sum(x[t+"_beats"] for x in r for t in a.PH),
                                  **{key:sum(x[key] for x in r) for key in ("high","signed","survive")})
            for item in a.criteria(rows):
                if (item["width_m"],item["mask"])!=(w,mask):
                    continue
                pair = dict(carry=bool(item["met"]))
                for name in a.NAMES:
                    pair[name] = dict(n=len(kept),**{key:item[name+"_"+y] for key,y in
                                      zip(("all","both","common","up","equal","down"),
                                          ("all","both","n","win","tie","loss"),strict=True)})
                pairs[item["pair"]] = pair
            by[mask] = dict(coverage=sum(x["eligible"] for x in kept),min_points=min(size),
                            max_points=max(size),total=sum(size),methods=methods,pairs=pairs)
        out[f"w{w}"] = by
    return out


def compare(x,y,path,stat,from_csv=False):
    if isinstance(x,dict):
        a.require(set(x)==set(y),path+" keys")
        for k,v in x.items():
            compare(v,y[k],path+"/"+k,stat,from_csv)
        return
    if isinstance(x,list):
        for i,(u,v) in enumerate(zip(x,y,strict=True)):
            compare(u,v,path+"/"+str(i),stat,from_csv)
        return
    stat["leaves"]+=1
    if x is None:
        stat["na"]+=1
        a.require(y=="NA",path)
    elif isinstance(x,float):
        diff = abs(x-float(y))
        a.require(math.isfinite(diff) and diff<=1e-9,path)
        stat["reals"]+=1
        if diff>stat["max_abs"]:
            stat["max_abs"],stat["at"] = diff,path
    else:
        stat["exact"]+=1
        a.require(str(x)==y if from_csv else type(x)==type(y) and x==y,path)


def check():
    data = a.load()
    rows,_,support = a.grid(data)
    metrics = {"csv":Counter(),"summary":Counter()}
    with (RECORD/"trials.csv").open(encoding="utf-8",newline="") as stream:
        actual = list(csv.DictReader(stream))
    a.require(list(actual[0])==list(rows[0]),"csv header")
    for i,(x,y) in enumerate(zip(rows,actual,strict=True)):
        compare(x,y,"row"+str(i+1),metrics["csv"],True)
    compare(rebuild(data,rows,support),json.loads((RECORD/"summary.json").read_bytes()),
            "summary",metrics["summary"])
    manifest = json.loads((RECORD/"manifest.json").read_bytes())
    allowed = [a.ROSTER,SPEC,a.TOP/"protocols/E038_额外位置.md",*sorted(a.SRC.glob("*.json"))]
    checked = {x.relative_to(a.TOP.parent).as_posix():a.digest(x) for x in allowed}
    a.require(all(manifest["inputs"][k]==v for k,v in checked.items()),"input hashes")
    outputs = {name:a.digest(RECORD/name) for name in ("trials.csv","summary.json")}
    a.require(outputs==manifest["outputs"] and len(rows)==manifest["rows"],"outputs")
    metrics.update(approved_inputs=len(checked),outputs=outputs,
                   unchecked=sorted(set(manifest["inputs"])-set(checked)),rows=len(rows))
    return metrics


if __name__=="__main__":
    a.emit({"diff.json":check()})
