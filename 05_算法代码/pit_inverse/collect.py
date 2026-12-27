"""Validate the A protocol, freeze all profiles' winner records and byte digests."""
import argparse
import csv
import io
import json
import math
from hashlib import sha256
from itertools import product
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RECORD=ROOT/"06_实验与结果/records/E029"
OUT=ROOT/"local/rehearsal/E029"
METHODS=("zero","corr","height_geom","height","splat_geom","splat","transport","ray_light")
WORLDS="PMF"
LAWS=("lambert","ls")
KEY=("group","law","rotate","noise","world","variant","method")


def need(ok,s):
    if not ok:
        raise ValueError(s)


def keyed(rows):
    table={}
    seen={}
    geometry={}
    for row in rows:
        k=tuple(row[f] for f in KEY)
        need(k not in table,"duplicate")
        g,law,r,s,w,v,m=k
        expected_sub="3" if v=="sub3" else "2"
        need(row["sub"]==expected_sub,"integral")
        need(row["assumed"]==(LAWS[1-LAWS.index(law)] if v=="wrong" else law),"reflection")
        need(float(row["reg"])==dict(low=.0001,high=.01).get(v,.001),"penalty")
        d=float(row["depth"])
        ident=(g,law,r,s,w,row["sub"])
        def hashed(b):
            return len(b)==64 and set(b)<=set("0123456789abcdef")
        need(hashed(row["image_sha"]) and seen.setdefault(ident,row["image_sha"])==row["image_sha"],"input")
        if m=="zero":
            need(d==0 and row["edge"]=="0" and all(not row[f] for f in
                 ("curve_sha","loss","index","sse","normal","out")),"null")
        else:
            j=int(row["index"])
            need(0<=j<=32 and abs(d+1-j*.125)<=.06250000001 and
                 int(row["edge"])==int(j==0 or j==32) and -1<=d<=3,"winner")
            need(hashed(row["curve_sha"]) and 0<=float(row["loss"])<math.inf,"curve")
            if m=="corr":
                need(all(not row[q] for q in ("sse","out","normal")),"correlation fields")
            else:
                need(0<=float(row["sse"])<=float(row["loss"]) and
                     0<=float(row["out"])<=1 and 0<=float(row["normal"])<2.e-10,"solver")
            if m=="corr" or m.endswith("_geom"):
                token=(*ident,m,row["reg"] if m!="corr" else "")
                # Geometry-only models calibrated with the flat law can change under mismatch.
                if m=="corr":
                    need(geometry.setdefault(token,d)==d,"correlation mismatch")
        table[k]=row
    expected={t for t in product(map(str,range(8)), LAWS, "01", ("0.0","0.002"),
             WORLDS, ("base","low","high","wrong","sub3"), METHODS)
              if t[5]=="base" or int(t[0])<4}
    need(table.keys()==expected,"incomplete study")
    return table


def write(path,data,action):
    if action=="create":
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    else:
        need(path.read_bytes()==data,"regeneration "+str(path))


def as_csv(rows):
    out=io.StringIO(newline="")
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode("utf8")


def collect(folder,action):
    need(folder.isalnum(),"name")
    folder=OUT/folder
    groups={}
    batch=[]
    for g in range(8):
        data=(folder/f"a{g:02}.csv").read_bytes()
        rows=list(csv.DictReader(io.StringIO(data.decode("utf8"))))
        need(all(r["group"]==str(g) for r in rows),"group")
        groups[g]={"sha256":sha256(data).hexdigest(),"rows":len(rows)}
        batch.extend(rows)
    keyed(batch)
    b=as_csv(batch)
    report={"phase":"A","groups":groups,"rows":len(batch),"table_sha256":sha256(b).hexdigest()}
    for path,data in (("A.csv",b),("A.json",(json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode())):
        write(RECORD/path,data,action)
    print(len(batch),len(b),report["table_sha256"])


def read_a():
    report=json.loads((RECORD/"A.json").read_bytes())
    data=(RECORD/"A.csv").read_bytes()
    need(report["table_sha256"]==sha256(data).hexdigest(),"table digest")
    rows=list(csv.DictReader(io.StringIO(data.decode("utf8"))))
    need(report["rows"]==len(rows)==4608,"number of rows")
    keyed(rows)
    for g in range(8):
        sub=[r for r in rows if int(r["group"])==g]
        rec=report["groups"][str(g)]
        need(len(sub)==rec["rows"] and sha256(as_csv(sub)).hexdigest()==rec["sha256"],"group digest")
    return rows


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--folder")
    arg.add_argument("--create",action="store_true")
    opt=arg.parse_args()
    if opt.folder:
        collect(opt.folder,"create" if opt.create else "check")
    elif opt.create:
        arg.error("provide A output folder")
    print("A checked",len(read_a()))
