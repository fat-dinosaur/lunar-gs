"""Check the frozen A -> B chain and count the comparisons in B_PLAN.md."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import io
import json
import math
import runpy
from pathlib import Path
import sys
from statistics import fmean
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pit_inverse.collect import RECORD, OUT, METHODS, need, as_csv, read_a, write

AXES=("group","law","rotate","noise","world")
B_METHODS=METHODS+("negative","shift")
FIXED="depth corr_crop a_sse a_objective a_active a_out a_normal albedo_sha".split()
FIELDS=(*AXES,"method",*FIXED,"b_turn","b_img_sha","mse","inside","outside",
        "unsupported","max_share","b_pred_sha")
A_SHA="419cadf216994ff19cdbef2f879d7a021fa262a7a3f26fa29335f953c5de44e8"
TOL_D=1e-8
TOL_M=1e-15


def digest(data):
    return sha256(data).hexdigest()


def identity(row):
    return tuple(row[k] for k in AXES)


def audit(rows):
    need(digest((RECORD/"A.csv").read_bytes())==A_SHA,"prior A table")
    proposals={(identity(a),a["method"]):a["depth"] for a in read_a() if a["variant"]=="base"}
    need(len(proposals)==1536,"missing A")
    table={}
    b_inputs={}
    a_fit={}
    predictions={}
    for r in rows:
        need(tuple(r)==FIELDS,"fields")
        k=identity(r)
        g,l,a,s,w=k
        turn,m=r["b_turn"],r["method"]
        need((k,"zero") in proposals and turn in ("0","1") and m in B_METHODS,"keys")
        need((k,m,turn) not in table,"duplicate")
        for f in ("b_img_sha","b_pred_sha","albedo_sha"):
            need(len(r[f])==64 and set(r[f])<=set("0123456789abcdef"),"digest syntax")
        sig=(g,l,s,w,turn)
        need(b_inputs.setdefault(sig,r["b_img_sha"])==r["b_img_sha"],"B changed with A or method")
        b=tuple(r[f] for f in FIXED)
        need(a_fit.setdefault((k,m),b)==b,"B-dependent refit")
        expected=float(proposals[k,m if m in METHODS else "transport"])
        need(float(r["depth"])==(-expected if m=="negative" else expected),"A depth")
        if r["corr_crop"]:
            need(m=="corr" and -1<=float(r["corr_crop"])<=3,"alternate crop")
        n=int(r["a_active"])
        need(0<n<=1681 and 0<=int(r["a_out"])<=n,"support")
        need(0<=float(r["a_normal"])<=2e-10 and
             0<=float(r["a_sse"])<=float(r["a_objective"])<math.inf,"solver")
        mse,inner,outer=map(float,[r["mse"],r["inside"],r["outside"]])
        need(all(0<=x<math.inf for x in (mse,inner,outer)) and
             math.isclose(882*mse,226*inner+656*outer,rel_tol=4e-14),"score partition")
        u,v=int(r["unsupported"]),float(r["max_share"])
        need(0<=u<=882 and 0<=v<=1.000000000001 and (u==0)==(v==0),"unsupported")
        predict=(r["b_img_sha"],r["albedo_sha"],r["depth"],m=="shift")
        result=(r["b_pred_sha"],mse,inner,outer)
        need(predictions.setdefault(predict,result)==result,"same inputs")
        table[k,m,turn]=r
    need(len(table)==3840 and len(a_fit)==1920 and len(b_inputs)==192,"incomplete B")
    return table


def manifest(rows):
    audit(rows)
    blocks={}
    for g in range(8):
        one=[r for r in rows if r["group"]==str(g)]
        blocks[str(g)]={"rows":len(one),"sha256":digest(as_csv(one))}
    return {"phase":"B","prior":A_SHA,"rows":len(rows),"groups":blocks,
            "table_sha256":digest(as_csv(rows))}


def decode(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf8"))))


def load_files(folder):
    need(folder.isalnum(),"folder")
    rows=[]
    for g in range(8):
        data=(OUT/folder/f"b{g:02}.csv").read_bytes()
        block=decode(data)
        need(len(block)==480 and all(r["group"]==str(g) for r in block) and
             data==as_csv(block),"group output")
        rows.extend(block)
    return rows


def read_b():
    data=(RECORD/"B.csv").read_bytes()
    rows=decode(data)
    need(data==as_csv(rows) and manifest(rows)==json.loads((RECORD/"B.json").read_text()),
         "B bytes or manifest")
    return rows


def differences(rows):
    # Import only when scoring. The two solvers did not see the validation depths.
    truth=runpy.run_path(str(Path(__file__).resolve().parents[1]/"pit_forward/model.py"))["truth"]
    ref={(identity(r),r["method"],r["b_turn"]):r for r in rows if r["method"] in ("zero","splat","height")}
    for r in rows:
        key=identity(r)
        m=r["method"]
        target=truth(int(r["group"]),r["world"]).depth
        for anchor in ("zero","splat","height"):
            if m==anchor:
                continue
            b=ref[key,anchor,r["b_turn"]]
            delta=None if m=="shift" else abs(float(b["depth"])-target)-abs(float(r["depth"])-target)
            row={k:r[k] for k in (*AXES,"b_turn","method")}
            yield dict(**row,ref=anchor,delta=delta,**{f:float(b[f])-float(r[f])
                       for f in ("mse","inside","outside")})


def tag(d,e):
    if d is None:
        return "shift"
    if abs(d)<=TOL_D or abs(e)<=TOL_M:
        return "tie"
    return ("p" if d>0 else "n")+("p" if e>0 else "n")


def summarise(rows):
    blocks=defaultdict(list)
    for item in differences(rows):
        key=(item["world"],item["ref"],item["method"])
        for mode in ("both",item["b_turn"]):
            blocks[(*key,mode)].append(item)
    out=[]
    for (w,a,m,mode),pairs in sorted(blocks.items()):
        n=len(pairs)
        need(n==(128 if mode=="both" else 64),"count")
        g=[[r for r in pairs if r["group"]==str(i)] for i in range(8)]
        need(all(len(s)==n//8 for s in g),"aggregation")
        for field in ("mse","inside","outside"):
            labels=[tag(r["delta"],r[field]) for r in pairs]
            bygroup=[fmean(x[field] for x in one) for one in g]
            out.append(dict(world=w,ref=a,method=m,b_turn=mode,region=field,n=n,
                   **{z:labels.count(z) for z in ("pp","pn","np","nn","tie","shift")},
                   d_improvement_m=fmean(r["delta"] for r in pairs) if m!="shift" else "",
                   mse_improvement=fmean(bygroup),mse_positive_groups=sum(x>TOL_M for x in bygroup),
                   **{f"g{i}":v for i,v in enumerate(bygroup)}))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder")
    p.add_argument("--create",action="store_true")
    args=p.parse_args()
    if args.create and not args.folder:
        p.error("specify original raw output folder")
    action="create" if args.create else "check"
    if args.folder:
        rows=load_files(args.folder)
        info=manifest(rows)
        for name,data in (("B.csv",as_csv(rows)),("B.json",(json.dumps(info,indent=2)+"\n").encode())):
            path=RECORD/name
            write(path,data,"check" if path.exists() else action)
    raw=read_b()
    result=summarise(raw)
    write(RECORD/"B_contrasts.csv",as_csv(result),action)
    print("checked",len(raw),digest(as_csv(raw)),len(result),digest(as_csv(result)))
