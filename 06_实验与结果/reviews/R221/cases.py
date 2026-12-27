"""Rebuild six.csv or five.csv in the current R221 directory. One serial worker."""
from pathlib import Path
import csv
import io
import itertools
import json
import sys
import time
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import RETRY,Trial,ROOT,RATIOS,MATS,LAWS,case,SHIFTS,axes,NAMES


def compact(sc,j,ratio,mode,m,l):
    RETRY.clear()
    r = case(sc,m,l)
    row = dict(mode=mode,j=j,ratio="%d_%d"%ratio,material=MATS[m],law=LAWS[l])
    row["risk"] = int(ratio==(1,3) and m==1 and l!=1)
    for gate in ("old","new"):
        row[gate] = r[gate]["choice"]
        row[gate+"_reason"] = r[gate]["reason"]
    for i,k in enumerate("abj"):
        name = r["winners"][i]
        w = r["fits"][name][i]
        row[k+"_win"] = name
        row[k+"_tie"] = int(r["tied"][i])
        row[k+"_runner"] = r["runner"][i]
        for c,x in zip(("alpha","along","across","beta"),[*w["x"],w["beta"]],strict=True):
            row[k+"_"+c] = float(x)
        for key in sorted(r["fits"]):
            row[k+"_"+key] = r["fits"][key][i]["rms"]
    row["rec_a"],row["rec_b"] = w["rec"]
    terms = [t for vals in r["fits"].values() for t in vals]
    row["retry"] = len(RETRY)
    row["multi"] = sum(t["multi"] for t in terms)
    row["spread"] = max(t["spread"] for t in terms)
    row["maxgrad"] = max(t["projected"] for t in terms)
    return row


def summary(rows):
    mode = rows[0]["mode"]
    if len(rows)!=432 or len({(r["j"],r["ratio"],r["material"],r["law"]) for r in rows})!=432:
        raise ValueError("denominator")
    out = dict(delta_en=SHIFTS[mode].tolist(),delta_axes=(SHIFTS[mode]@axes.T).tolist())
    for key in ("old","new"):
        c = Counter(r[key] for r in rows)
        f = [r for r in rows if r[key]!="true"]
        high = sum(r["risk"] for r in f)
        out[key] = dict(truth=c["true"],reject=c["reject"],wrong=len(f)-c["reject"],
                        counts=dict(c),failure=len(f),high=high,outside=len(f)-high,
                        plain_truth=sum(r[key]=="true" and r["material"]=="plain" for r in rows),
                        reason=dict(Counter(r[key+"_reason"] for r in rows if r[key]=="reject")))
    out["retry"] = sum(r["retry"] for r in rows)
    out["ties"] = sum(r[k+"_tie"] for r in rows for k in "abj")
    out["parameter_disagreements"] = sum(r["multi"] for r in rows)
    out["maxgrad"] = max(r["maxgrad"] for r in rows)
    out["spread"] = max(r["spread"] for r in rows)
    out["same_three"] = sum(r["a_win"]==r["b_win"]==r["j_win"] for r in rows)
    out["joint"] = dict(Counter(r["j_win"] for r in rows))
    out["rec_max"] = max(r["rec_"+k] for r in rows for k in "ab")
    out["ratio_max"] = max(r["rec_"+k]/r[k+"_runner"] for r in rows for k in "ab")
    out["max_along"] = max(abs(r[k+"_along"]) for r in rows for k in "abj")
    return out


def run(mode):
    start = time.perf_counter()
    rows = []
    for ratio in RATIOS:
        for j in range(12):
            sc = Trial(j,ratio,mode)
            for m,l in itertools.product((1,0,2,3),range(3)):
                r = compact(sc,j,ratio,mode,m,l)
                if mode=="six" and r["new"]!="co4":
                    print("exception",r,flush=True)
                rows.append(r)
        print(mode,ratio,len(rows),Counter(r["new"] for r in rows),round(time.perf_counter()-start,2))
    return rows


def archive(name,modes):
    data = {mode:run(mode) for mode in modes}
    info = {mode:summary(rows) for mode,rows in data.items()}
    text = json.dumps(info,sort_keys=True,indent=2,allow_nan=False)+"\n"
    buf = io.StringIO()
    rows = sum(data.values(),[])
    w = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in r.items()})
    for ext,payload in (("csv",buf.getvalue()),("json",text)):
        p = ROOT/(name+"."+ext)
        if p.exists():
            if p.read_text(encoding="utf-8")!=payload:
                raise ValueError("archive mismatch "+p.name)
        else:
            with p.open("x",encoding="utf-8",newline="") as f:
                f.write(payload)
    print(text)


if __name__=="__main__":
    name, = sys.argv[1:]
    archive(name,{"six":["six"],"five":["zero","small","big"]}[name])
