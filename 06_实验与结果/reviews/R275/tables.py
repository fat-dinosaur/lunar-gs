"""Pinned lightweight v0.19 tables. No arrays, author code or repository discovery at run time."""
from pathlib import Path
from hashlib import sha256
import csv
import io
import json
from math import fsum, isclose
from statistics import fmean

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
PAIRS = tuple(f"{s}_{l}" for s in "ABC" for l in (30, 270))
GRID = ("B0", "B1p5", "B3", "B6", "B12", "B24", "B48", "B96", "B192")
BASE = "73a4102e0ee94ef3b31ed10b3d6b9408e13f5228"
TRIALS = (49, 53, 54, 55, 56)
FILES = [f"records/E0{i}/trials.csv" for i in TRIALS]
FILES += ["records/E049/coverage.csv"]
FILES += [f"records/E0{i}/predictions.json" for i in (53,54,55,56)]
FILES += ["reviews/"+p+".csv" for p in (
    "R253/spatial","R253/geometry","R253/strata","R261/blocks","R261/flat",
    "R261/removal","R261/planes","R267/scores","R267/groups","R267/shared","R267/spatial")]
FILES += [f"records/E0{i}/README.md" for i in TRIALS]
FILES += [f"reviews/R{i}/README.md" for i in (253,261,267)]


def require(ok, *args):
    if not ok:
        raise ValueError(args)


def close(x,y,*args):
    require(isclose(x,y,rel_tol=1e-10,abs_tol=1e-8),x,y,*args)


def validate():
    src = json.loads((HERE/"pins.json").read_bytes())
    require(src["commit"]==BASE and set(FILES)==set(src["sha256"]),"wrong input list")
    for p in FILES:
        raw = (P/p).read_bytes().replace(b"\r\n",b"\n")
        require(sha256(raw).hexdigest()==src["sha256"][p],p)


def read(name):
    require(name in FILES,name)
    with (P/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def review(short):
    return read("reviews/"+short+".csv")


def index(rows,fields):
    key = lambda r: tuple(r[f] for f in fields)
    out = {key(r):r for r in rows}
    require(len(out)==len(rows),"duplicate key",fields)
    return out


def dump(rows):
    f = io.StringIO()
    cols = list(rows[0])
    writer = csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(list(row)==cols,"inconsistent columns")
        writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})
    return f.getvalue()


def as_json(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n"


def groups():
    yield "pooled", PAIRS
    for p in PAIRS:
        yield p,(p,)
    for s in "ABC":
        yield s,tuple(p for p in PAIRS if p[0]==s)
        yield "drop_"+s,tuple(p for p in PAIRS if p[0]!=s)


def successes(row):
    n = int(row["n"])
    if n==0:  # Zero count only on an empty set. Rates and means are undefined.
        require(all(row[k] in ("","0") for k in ("gross","lt20","d_gt1")),row)
        return (0,0,0)
    return (n-int(row["gross"]),int(row["lt20"]),n-int(row["d_gt1"]))


class Bench:
    def __init__(self):
        validate()
        self.rows = {}
        for i in TRIALS:
            entries = read(f"records/E0{i}/trials.csv")
            for r in entries:
                if i==49:
                    r["mode"] = "/".join([r["init"],r["view"],r["mode"]])
            self.rows[i] = index(entries,("pair","mode","layer"))
        self.cover = index(read("records/E049/coverage.csv"),("pair","init"))
        self.pred = {i:json.loads((P/f"records/E0{i}/predictions.json").read_bytes())["blocks"]
                     for i in (53,54,55,56)}
        self.check()

    def row(self,e,p,mode,layer="all"):
        return self.rows[e][p,mode,layer]

    def blocks(self,e,p):
        return [r for r in self.pred[e].values() if r["key"]==p]

    def count(self,p):
        return sum(r["n"] for r in self.blocks(55,p))

    def matched(self,p):
        return int(self.cover[p,"sgbm"]["fixed"])

    def check(self):
        require(all(len(b)==36 and b.keys()==self.pred[55].keys() for b in self.pred.values()),"blocks")
        for k,t in self.pred[53].items():
            require(k==f"{t['key']}_{t['y']}" and t["key"] in PAIRS,k)
            for i in (54,55,56):
                v = self.pred[i][k]
                require((t["key"],t["y"],t["n"])==
                        (v["key"],v["y"],v["queries" if i==54 else "n"]),i,k)
            c = {m:ab[0] for m,ab in t["counts"].items()}
            require(c["photo"]==t["n"] and c["raw"]==c["G"]==0 and
                    c["N"]==c["NA"]==c["N0"] and c["C"]==c["CA"]==c["C0"] and
                    c["B1p5"]==t["signals"]["pair_gap"] and
                    all(c[a]>=c[b] for a,b in zip(GRID,GRID[1:])),k)
        for p in PAIRS:
            for init in ("sgbm","photo"):
                r = self.cover[p,init]
                require(self.matched(p)==int(r["fixed"])==int(r["intersect"]),p)
                for m in ("zero","G","N","M","X"):
                    require(self.matched(p)==int(r[m+"_on_initial"])<=int(r[m+"_on_q"])<=int(r["q"]),p,m)
            require(len(self.blocks(55,p))==6 and self.matched(p)<=self.count(p),p)
        for e in TRIALS:
            for (p,m,l),r in self.rows[e].items():
                if l!="all":
                    continue
                pieces = [self.row(e,p,m,k) for k in ("fine","mid","gross")]
                require(self.matched(p)==int(r["n"]),p,m)
                fields = ["n"]
                if e==56:
                    fields += ["one","meter","half","two","found","complete","quarter"]
                else:
                    fields += ["gross","lt20","lt100","d_gt1","new_gross","remain_gross"]
                    require(int(r["gross"])==int(r["new_gross"])+int(r["remain_gross"]),m)
                    close(float(r["mae"])*int(r["n"]),fsum(int(u["n"])*float(u["mae"]) for u in pieces),e,p,m)
                for field in fields:
                    require(int(r[field])==sum(int(u[field]) for u in pieces),e,m,p,field)
                for u in pieces:
                    require(int(u["n"])==int(self.row(53,p,"raw",u["layer"])["n"]),p,e,m,u["layer"])
        for p in PAIRS:
            for layer in ("all","fine","mid","gross"):
                for ea,a,eb,b in [(49,"sgbm/center/raw",53,"raw"),(49,"photo/center/raw",53,"photo"),
                                   (53,"raw",54,"raw"),(54,"raw",55,"raw"),(54,"IP",55,"IP"),
                                   (54,"IL",55,"IL"),(54,"BL",55,"BL")]:
                    u,v = self.row(ea,p,a,layer),self.row(eb,p,b,layer)
                    require(successes(u)==successes(v),p,a,b,layer)
                    close(float(u["mae"]),float(v["mae"]),p,a,b,layer)
        require(sum(map(self.matched,PAIRS))==1420202 and sum(map(self.count,PAIRS))==2854979,"size")
