"""E038 independent reconstruction using public masks, second moments and the E036 roster."""
from __future__ import annotations
import csv
from decimal import Decimal as D, getcontext
from hashlib import sha256
from itertools import product
import io
import json
import math
from pathlib import Path
import struct
import sys

getcontext().prec = 50
HERE = Path(__file__).resolve().parent
TOP = HERE.parents[1]
SRC = TOP/"replication/E038/panels"
ROSTER = TOP/"records/E036/trials.csv"
WIDTHS = (128,64)
K = tuple(range(-7,8))
MASKS = ("all","clean","guard")
NAMES = ("identity","east","north")
PAIRS = ("TF","GT","PT","GP")
PH = ("a","b")
MODELS = "FTGP"


def require(cond, key):
    if not cond:
        raise ValueError(key)


def avg(values):
    return math.fsum(values)/len(values) if values else None


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def decode(m):
    raw = bytes.fromhex(m["bits"])
    require(len(raw)==512, "length")
    # Increasing index order, low bit first, origin southwest.
    keep = tuple(i for i in range(4096) if raw[i//8] >> (i%8) & 1)
    counts = [0]*4
    for i in keep:
        north,east = divmod(i,64)
        counts[2*(north>=32)+(east>=32)] += 1
    sig = sha256(struct.pack("<"+"i"*len(keep),*keep)).hexdigest()
    require((len(keep),counts,sig)==(m["n"],m["quadrants"],m["digest"]),"mask fields")
    return frozenset(keep),min(counts)


def coverage(n,q):
    return n>=128 and q>=16


def evaluate(v,n,q):
    if v is None:
        require(n==0, "missing moment")
        return dict(rms=None,raw=[None]*3,valid=False,why="empty")
    require(n>0 and len(v)==5,"moment count")
    a,b,*cross = map(D,v)
    require(a>=0 and b>=0 and all(c*c<=a*b for c in cross),"invalid covariance")
    rms = min(a,b).sqrt()
    raw = [float(c/(a*b).sqrt()) if a*b else None for c in cross]
    flags = [name for name,flag in (("count",n<128),("quadrant",q<16),
             ("texture1",a<D("0.000009")),("texture2",b<D("0.000009"))) if flag]
    return dict(rms=float(rms),raw=raw,valid=not flags,why="+".join(flags) or "ok")


def old_rows():
    out = {}
    with ROSTER.open(encoding="utf-8",newline="") as stream:
        for x in csv.DictReader(stream):
            if x["method"]!="I":
                continue
            key = int(x["width_m"]),int(x["k"]),x["model"]
            require(key not in out,"roster duplicate")
            scores = [x[t+"_"+s] for t,s in product(PH,("score","transfer"))]
            high = all(y!="NA" and D(y)>=D(".96") for y in scores)
            require(int(high and D(x["max_gap"])<=4)==int(x["witness"]),"old witness")
            out[key] = x
    require(set(out)==set(product(WIDTHS,K,MODELS)),"roster keys")
    return out


def load():
    paths = {(w,k):SRC/f"k{k+7:02d}_w{w:03d}.json" for w,k in product(WIDTHS,K)}
    require(set(paths.values())==set(SRC.glob("*.json")),"panels")
    return {key:json.loads(path.read_bytes(),parse_float=D) for key,path in paths.items()}


def verify(p,old):
    w,k = p["width"],p["k"]
    require(0<=p["old_error"]<=D("1e-9") and len(p["spacing"])==len(p["lines"])==2
            and min(p["spacing"])>0 and all(0<=a<=b for a,b in p["lines"]),"geometry fields")
    require(all(int(old[w,k,m]["tau"])==p["tau"] for m in MODELS),"offset")
    expected = {m+t for m,t in product(MODELS,PH) if int(old[w,k,m][t+"_d"])}
    require(all(a[0] in "GP" for a in expected),"unexpected relief")
    prev = {a:frozenset(range(4096)) for a in expected|{"base"}}
    require([g["tag"] for g in p["groups"]]==list(MASKS),"group labels")
    rows = []
    for g in p["groups"]:
        b = g["tag"]
        ix,q = decode(g["mask"])
        require(ix<=prev["base"] and (b!="all" or len(ix)==4096),"nesting")
        prev["base"] = ix
        require(set(g["extra"])==expected and set(g["moments"])==
                {m+t for m,t in product(MODELS,PH)},"group entries")
        shared = {}
        for m,t in product(MODELS,PH):
            pred = old[w,k,m]
            key = tuple(pred[t+"_"+f] for f in ("index","label"))
            values = g["moments"][m+t]
            require(values==shared.setdefault(key,values),"reused prediction")
        rows.append(dict(width_m=w,k=k,tau=p["tau"],mask=b,n=len(ix),q=q,
                         eligible=int(coverage(len(ix),q)),extras=len(expected),
                         spacing1=p["spacing"][0],spacing2=p["spacing"][1]))
        for a,control in g["extra"].items():
            js,_ = decode(control["mask"])
            require(js<=ix and js<=prev[a] and len(control["moments"])==3,"control support")
            if js==ix:
                require(control["moments"][0]==g["moments"][a],"recomputed original")
            prev[a]=js
    return rows


def row(p,g,m,pred):
    b = g["tag"]
    mask = g["mask"]
    n,q = mask["n"],min(mask["quadrants"])
    r = dict(k=p["k"],width_m=p["width"],method=m,mask=b,tau=p["tau"],n=n,
             min_quadrant=q,eligible=int(coverage(n,q)),old_witness=int(pred["witness"]))
    diag = []
    ds = []
    for t in PH:
        a = evaluate(g["moments"][m+t],n,q)
        d = int(pred[t+"_d"])
        ds.append(d)
        r[t+"_rms"] = a["rms"]
        for name,value in zip(NAMES,a["raw"],strict=True):
            r[t+"_"+name] = value if a["valid"] else None
        support,qs = None,None
        extra = g["extra"].get(m+t)
        statuses = ["zero"]*3
        vals = [None]*3
        if extra is not None:
            support = extra["mask"]["n"]
            qs = min(extra["mask"]["quadrants"])
            controls = [evaluate(x,support,qs) for x in extra["moments"]]
            statuses = [c["why"] for c in controls]
            vals = [c["raw"][0] if c["valid"] else None for c in controls]
        beats = None not in vals and vals[0]>max(vals[1:])
        r.update({t+"_"+key:v for key,v in dict(amplitude=d,support=support,orig=vals[0],
                   flat=vals[1],flip=vals[2],beats=int(beats)).items()})
        diag.append(dict(width_m=p["width"],k=p["k"],mask=b,method=m,phase=t,
                         reason=a["why"],raw=a["raw"][0],extra_n=support,extra_q=qs,
                         orig=statuses[0],flat=statuses[1],flip=statuses[2]))
    for name in NAMES:
        vals = [r[t+"_"+name] for t in PH]
        r[name+"_ok"] = int(None not in vals)
        r[name] = min(vals) if None not in vals else -1.
    r["high"] = int(r["identity"]>=.96)
    r["survive"] = int(r["old_witness"] and r["high"])
    r["signed"] = int(r["survive"] and ds[0]*ds[1]>0 and r["a_beats"] and r["b_beats"])
    return r,diag


def grid(data):
    old = old_rows()
    rows,reasons,support = [],[],[]
    for key,p in data.items():
        require(key==(p["width"],p["k"]),"id")
        support.extend(verify(p,old))
        for g,m in product(p["groups"],MODELS):
            item,diag = row(p,g,m,old[key+(m,)])
            rows.append(item)
            reasons.extend(diag)
    return rows,reasons,support


def indexed(rows):
    idx = {(r["width_m"],r["mask"],r["k"],r["method"]):r for r in rows}
    require(len(idx)==len(rows)==360,"trial keys")
    return idx


def criteria(rows):
    idx = indexed(rows)
    out = []
    for w,b,c in product(WIDTHS,MASKS,PAIRS):
        item = dict(width_m=w,mask=b,pair=c)
        for name in NAMES:
            gain,common = [],[]
            for k in K:
                x,y = [idx[w,b,k,m] for m in c]
                d = x[name]-y[name]
                gain.append(d)
                if x[name+"_ok"] and y[name+"_ok"]:
                    common.append(d)
            metrics = dict(all=avg(gain),n=len(common),both=avg(common),
                           win=sum(v>0 for v in gain),tie=gain.count(0),loss=sum(v<0 for v in gain),
                           observed_win=sum(v>0 for v in common),observed_tie=common.count(0))
            item.update({name+"_"+a:v for a,v in metrics.items()})
        item["met"] = int(item["identity_all"]>0 and (item["identity_both"] or 0)>0
                          and item["identity_win"]>=9 and
                          item["identity_all"]>max(item["east_all"],item["north_all"]))
        out.append(item)
    return out


def summary(data,rows,support):
    info = dict(inputs={p.name:digest(p) for p in sorted(SRC.glob("*.json"))},roster=digest(ROSTER),
                masks_checked=len(support)+sum(r["extras"] for r in support),
                old_max_error=float(max(p["old_error"] for p in data.values())))
    for w,b in product(WIDTHS,MASKS):
        matches = [x for x in rows if x["width_m"]==w and x["mask"]==b]
        tt = [x for x in support if x["width_m"]==w and x["mask"]==b]
        extra = [(x,t) for x,t in product(matches,PH) if x[t+"_amplitude"]]
        valid = [(x,t) for x,t in extra if all(x[t+"_"+tag] is not None for tag in ("orig","flat","flip"))]
        item = dict(total=sum(x["n"] for x in tt),eligible=sum(x["eligible"] for x in tt),
                    minimum=min(x["n"] for x in tt),maximum=max(x["n"] for x in tt),
                    relief=len(extra),relief_valid=len(valid),beats=sum(x[t+"_beats"] for x,t in valid))
        for m in MODELS:
            z = [r for r in matches if r["method"]==m]
            item[m] = dict(n=sum(x["identity_ok"] for x in z),
                           **{a:[x["k"] for x in z if x[a]] for a in ("high","survive","signed")},
                           **{a:avg([x[a] for x in z]) for a in NAMES})
        info[f"{w}_{b}"] = item
    return info


def encoded(name,values):
    if name.endswith(".json"):
        return json.dumps(values,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n"
    buf = io.StringIO()
    writer = csv.DictWriter(buf,list(values[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    return buf.getvalue()


def emit(payload):
    require(sys.argv[1:] in ([],["--create"]),"supply no args or --create")
    create = len(sys.argv)>1
    if create:
        require(not any((HERE/name).exists() for name in payload),"refuse overwrite")
    for name,values in payload.items():
        path = HERE/name
        text = encoded(name,values)
        if create:
            with path.open("x",encoding="utf-8",newline="") as f:
                f.write(text)
        else:
            require(path.read_text(encoding="utf-8")==text,"mismatch "+name)
        print(name,len(values),sha256(text.encode()).hexdigest()[:16])


if __name__=="__main__":
    data = load()
    rows,reasons,support = grid(data)
    emit({"rows.csv":rows,"reasons.csv":reasons,"support.csv":support,
          "criteria.csv":criteria(rows),"audit.json":summary(data,rows,support)})
