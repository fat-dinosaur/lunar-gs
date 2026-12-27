"""R229. Paired counterfactual on a disclosed subset of R221. No image input."""
from collections import Counter
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys

for lib in ("OMP", "MKL", "OPENBLAS", "BLIS", "NUMEXPR", "VECLIB_MAXIMUM"):
    os.environ[lib+"_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent
INPUT = {
    "R221/five.csv": "c603e59402eda45edc722b68419ea765da324742e1e57a61486e5a9886f26544",
    "R221/fit.py": "87ec184fc92eb2300022f0ba7b75a6e6075abafc213f4d0eb96febe06954372b",
    "R221/engine.py": "9cdcc0bd79c4db351a019014c929973ba5ba148d39fe86bb9800d257d209875f",
    "R201/directions.json": "7c13f774fa377949a6ff151190dbb5567026d971a14b49c2eca7fd33aaa65753",
    "R221/PLAN.md": "84bc174630ee47d6fbc0ef5e4812e246c437267b761eceefc9cc2bc62a9a04bd"
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def raw(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


for name, dig in INPUT.items():
    require(sha256(raw(ROOT.parent/name)).hexdigest() == dig, name)
sys.path.insert(0, str(ROOT.parent/"R221"))
import numpy as np
import scipy
from fit import case, Trial, MATS, LAWS, RETRY, NAMES, SETS


class Locked(Trial):
    def anonymous(self, idx, mat, law):
        # The synthesised readings (left, right) are untouched. Making the two
        # columns identical selects the existing flat-alpha branch of fit.py.
        require(law == LAWS.index("LS"), "generation law")
        left, u, v, right = super().anonymous(idx, mat, law)
        return left, u[:, [1, 1]], v[:, [1, 1]], right


def recount(stats, trial, mat, locked):
    """Recalculate scores from original channels and test the published new rule."""
    data = stats["fits"]
    details = {}
    for i, name in enumerate(NAMES[:5]):
        left, u, v, right = Trial.anonymous(trial, i, mat, LAWS.index("LS"))
        for k, phase in enumerate(SETS):
            est = data[name][k]
            alpha,d,h = est["x"]
            require(not locked or alpha == 0., "alpha escaped")
            weights = np.array([alpha,1.-alpha])
            z = left - np.log(u@weights) - right(np.array([d,h])) + np.log(v@weights)
            r = z - est["beta"]
            score = np.linalg.norm(r[phase])/np.sqrt(r[phase].size)
            require(abs(r[phase].mean()) < 3e-13 and abs(score-est["rms"]) < 3e-13,
                    "score reproduction")
            if k == 2:
                details[name] = [float(np.linalg.norm(r[t])/np.sqrt(r[t].size)) for t in SETS[:2]]
    ranks = [sorted(data, key=lambda key: data[key][t]["rms"]) for t in range(3)]
    names = [o[0] for o in ranks]
    second = [data[o[1]][t]["rms"] for t,o in enumerate(ranks)]
    along = [abs(data[name][k]["x"][1]) for k,name in enumerate(names)]
    rec = details[names[-1]]
    require(names == stats["winners"] and np.allclose(second,stats["runner"],rtol=0,atol=1e-13),
            "ranking")
    ok = (len(set(names)) == 1 and max(along) < .76 and max(rec) <= .008
          and all(data[name][t]["rms"]+1e-9 < second[t] for t,name in enumerate(names))
          and all(second[t] > 1e-9 and 2*rec[t] <= second[t] for t in range(2)))
    require(stats["new"]["choice"] == (names[0] if ok else "reject"), "gate")
    return rec,second,along


def run():
    with (ROOT.parent/"R221/five.csv").open(encoding="utf8",newline="") as f:
        prior = [r for r in csv.DictReader(f) if
                 (r["mode"],r["ratio"],r["law"]) == ("big","1_3","LS")]
    require(len(prior) == 48 and all(r["new"]=="up4" for r in prior), "selection")
    require({(int(r["j"]),r["material"]) for r in prior} ==
            {(j,m) for j in range(12) for m in MATS}, "incomplete grid")
    rows = []
    example = {}
    for base in sorted(prior,key=lambda r:(int(r["j"]),r["material"])):
        j,mat = int(base["j"]), MATS.index(base["material"])
        for mode, cls, n, m, reverse in (("free",Trial,3,5,False),
                                         ("locked",Locked,3,5,False),
                                         ("dense",Locked,5,9,True)):
            RETRY.clear()
            trial = cls(j,(1,3),"big",n)
            result = case(trial,mat,LAWS.index("LS"),nodes=m,reverse=reverse)
            rec, second, along = recount(result,trial,mat,mode!="free")
            fit = result["fits"]
            ranks = result["winners"]
            row = dict(j=j,material=MATS[mat],run=mode,choice=result["new"]["choice"],
                       reason=result["new"]["reason"],retries=len(RETRY))
            if mode == "free":
                require(row["choice"] == base["new"] and row["reason"] == base["new_reason"], "base gate")
            for k, tag in enumerate("abj"):
                win = fit[ranks[k]][k]
                row[tag+"_winner"] = ranks[k]
                row[tag+"_second"] = second[k]
                for cname,term in zip(("alpha","along","across","beta"),[*win["x"],win["beta"]],strict=True):
                    row[tag+"_"+cname] = term
                for name in NAMES[:5]:
                    row[tag+"_"+name] = fit[name][k]["rms"]
                    if mode == "free":
                        require(abs(row[tag+"_"+name]-float(base[tag+"_"+name])) < 5e-10,"base scores")
            row.update(rec_a=rec[0],rec_b=rec[1],max_along=max(along),
                       max_ratio=max(rec[k]/second[k] for k in (0,1)),
                       max_start_spread=max(item["spread"] for items in fit.values() for item in items))
            if j==0 and MATS[mat]=="sines":
                example[mode]=result
            rows.append(row)
    csvout=StringIO()
    table=csv.DictWriter(csvout,fieldnames=list(rows[0]),lineterminator="\n")
    table.writeheader()
    for r in rows:
        table.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in r.items()})
    summary = {}
    for mode in ("free","locked","dense"):
        part=[r for r in rows if r["run"]==mode]
        summary[mode] = dict(counts=Counter(r["choice"] for r in part),
                 reasons=Counter(r["reason"] or "pass" for r in part),
                 materials={nm:Counter(r["choice"] for r in part if r["material"]==nm) for nm in MATS},
                 retries=sum(r["retries"] for r in part),
                 max_start_spread=max(r["max_start_spread"] for r in part))
    summary["transitions"]=Counter(a["choice"]+"/"+b["choice"]
                                    for a,b in zip(rows[1::3],rows[2::3],strict=True))
    print(json.dumps(summary,sort_keys=True))
    rawcsv=csvout.getvalue().encode("ascii")
    info=dict(summary=summary,inputs=INPUT,table_sha256=sha256(rawcsv).hexdigest(),
              numpy=np.__version__,scipy=scipy.__version__,first=example)
    return {"pairs.csv":rawcsv,"results.json":(json.dumps(info,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true",help="write new files only")
    opt=parser.parse_args()
    for name, payload in run().items():
        path=ROOT/name
        if opt.create:
            with path.open("xb") as f:
                f.write(payload)
        else:
            require(raw(path)==payload,"archive differs: "+name)
        print(name,sha256(payload).hexdigest())
