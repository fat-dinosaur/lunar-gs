"""Public design only. No program in this module can load private packet files."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import csv
import json
from math import isfinite

from jackson_image.contract import METHODS, SIZES, read_seal, require

ROOT=Path(__file__).resolve().parents[2]
EX=ROOT/"06_实验与结果"
REGION=ROOT/"04_月球数据"/"next_region"
PROTOCOL=EX/"protocols/E014.json"
STORE=EX/"replication/E014"
SPEC=json.loads(PROTOCOL.read_text(encoding="utf8"))
ORBITS=tuple(SPEC["orbits"])
READOUTS=("disc","point")
CATEGORIES=("same","cross")
DOMAINS=("common6","common","fixed")
CAPS=tuple(SPEC["cap_m"])
require(SPEC["id"]=="E014" and tuple(SPEC["methods"])==METHODS and CAPS==(1,5,20)
        and len(set(ORBITS))==len(ORBITS)==16 and SPEC["minimum_coverage"]==.5
        and SPEC["gain_gt_m"]==.01 and SPEC["leave_one_gt_m"]==0, "wrong design")


@dataclass(frozen=True)
class Edge:
    kind:str
    window:str
    a:str
    b:str
    denominator:int
    orbit:int

    @property
    def weight(self):
        return Fraction(1,self.denominator)


def read(name):
    with (REGION/(name+".csv")).open("r",encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def design():
    centers=read("centers")
    order=[(x["window"],x["local_id"]) for x in read("spots")]
    sites={x["window"]:int(x["orbit"]) for x in centers}
    keys={k:w for w,k in order}
    require(len(sites)==len(centers)==436 and set(sites.values())==set(ORBITS)
            and len(keys)==len(order)==3148 and set(keys.values())==set(sites)
            and sum(int(c["frames"]) for c in centers)==1015, "design population")
    require(len({k.rsplit("/",1)[0] for k in keys})==1015,"frame denominator")
    blocks=defaultdict(list)
    for window,k in order:
        require(int(k.split("/")[0])==sites[window],"wrong orbit")
        blocks[window].append(k)
    seen=set()
    weight=Counter()
    count=Counter()
    edges=[]
    for r in read("edges"):
        kind,w,a,b=[r[k] for k in ("kind","window","a","b")]
        pair=frozenset((a,b))
        require(len(pair)==2 and pair not in seen and keys[a]==keys[b]==w,"invalid edge membership")
        seen.add(pair)
        equal=a.rsplit("/",1)[0]==b.rsplit("/",1)[0]
        require(kind==("same" if equal else "cross"),"edge kind")
        e=Edge(kind,w,a,b,int(r["weight_denominator"]),sites[w])
        require(e.denominator>0,"weight")
        weight[kind,e.orbit]+=e.weight
        count[kind]+=1
        edges.append(e)
    require(count=={"same":4202,"cross":6547} and len(weight)==32
            and set(weight.values())=={Fraction(1,16)},"wrong strata or orbit mass")
    return centers,order,blocks,edges


def public(folder,pin):
    index,rows=read_seal(Path(folder),pin)
    centers,order,blocks,edges=design()
    receipt_edges=[]
    for c,r in zip(centers,rows,strict=True):
        p=r["binding"]["position"]
        require(p["site"]==c["window"] and int(p["orbit"])==int(c["orbit"])
                and p["point_keys"]==blocks[p["site"]] and p["frames"]==int(c["frames"])
                and p["same_edges"]==int(c["same"]), "wrong receipt station")
        receipt_edges.extend((p["site"],e["key_a"],e["key_b"],e["inv_weight"])
                             for e in r["same_edges"])
    require(sorted(receipt_edges)==sorted((e.window,e.a,e.b,e.denominator)
                for e in edges if e.kind=="same"),"same edge mismatch")
    return index,rows


def observations(rows):
    centers,order,blocks,edges=design()
    beams={}
    for r,c in zip(rows,centers,strict=True):
        require([s["key"] for s in r["spots"]]==blocks[c["window"]],"point order")
        for s in r["spots"]:
            for readout in READOUTS:
                flags=[]
                for domain in DOMAINS:
                    d=s[domain]
                    flag=d[readout+"_full"]
                    values=d[readout+"_m"]
                    require(type(flag) is bool and len(values)==SIZES[domain],"readout length")
                    for value in values:
                        require((type(value) in (int,float) and isfinite(value)) if flag
                                else value is None,"invalid missingness")
                    flags.append(flag)
                    require(d["disc_full"]<=d["point_full"],"readout nesting")
                require(flags[1]<=flags[0]<=flags[2],"mask nesting")
            beams[s["key"]]=s
    eligible={k:beams[k]["fixed"]["point_full"] for w,k in order}
    return beams,eligible,order,edges


def references(order,eligible,records):
    refs={}
    counts=Counter()
    zero=set()
    require(len(records)==len(order)==len(eligible) and type(records) is list,"missing reference rows")
    for (w,k),r in zip(order,records,strict=True):
        require(set(r)=={"window","local_id","relative_mm","reason"} and
                (r["window"],r["local_id"])==(w,k) and k not in refs,"reference order")
        n,why=r["relative_mm"],r["reason"]
        if not eligible[k]:
            require(n is None and why=="prediction_missing","unavailable prediction")
        elif n is None:
            require(why in ("radius_missing","radius_nonpositive"),"missing reason")
        else:
            require(type(n) is int and abs(n)<2**32 and why=="","bad value")
            if w not in zero:
                require(n==0,"window origin")
                zero.add(w)
        counts[why or "valid"]+=1
        refs[k]=n
    return refs,dict(counts)
