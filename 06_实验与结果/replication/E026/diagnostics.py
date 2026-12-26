"""E026 post-disclosure intersection audit. No model calls or score edits."""
import csv
import io
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import stdev
from archive26 import archive, owner, check, put

HERE = Path(__file__).resolve().parent
FAMILIES = ("crater", "rim", "rough")
CONDITIONS = ("middle", "stress")


def read():
    files = archive()
    j = json.loads(files["summary.json"])
    rows = list(csv.DictReader(io.StringIO(files["scenes.csv"].decode())))
    key = {(int(r["group"]), r["family"], r["regime"], r["method"]):r for r in rows}
    check(len(rows) == len(key) == 9216, "key")
    return key, j


def stats(key, j, method):
    counts = []
    metrics = []
    family = {f:[] for f in FAMILIES}
    for g in range(64):
        group = []
        differences = []
        for f in FAMILIES:
            for c in CONDITIONS:
                a,b = (key[g,f,c,m] for m in ("plane",method))
                check(a["case"] == b["case"] and a["a"] == b["a"], "pair")
                def delta(k):
                    return float(a[k])-float(b[k])
                def win(keys):
                    return int(all(delta(k)>1e-8 and delta(k)>=.01*float(a[k]) for k in keys))
                ok = win(("h","d"))
                central = ok*win(("inner_h","inner_d"))
                shape = ok*win(("p","l"))
                check((ok,central,shape) == tuple(int(b[x]) for x in
                      ("useful","central","shape")), "score")
                loss = int(delta("p") < -1e-8 and 0 <= float(b["b"]) <= float(a["a"])
                           and float(b["b"]) < float(a["b"]) <= float(a["a"]))
                check(ok*loss == int(b["lossy"]), "attenuation")
                damage = int(any(delta(x)<-1e-10 for x in ("inner_h","inner_d")))
                row = dict(useful=ok, central=central, shape=shape, joint=central*shape,
                           attenuation=ok*loss, inner_harm=ok*damage, central_loss=central*loss,
                           worse=int(any(delta(x)<-1e-10 for x in ("h","d"))))
                group.append(row)
                family[f].append(row)
                differences.append({x:delta(x) for x in ("h","d","inner_h","inner_d","p","l")})
        counts.append({k:sum(r[k] for r in group) for k in group[0]})
        metrics.append({k:fsum(r[k] for r in differences)/6 for k in differences[0]})
    both = sum(min(r["central"],r["shape"])>=2 for r in counts)
    votes = {k:sum(r[k]>=2 for r in counts) for k in counts[0]}
    for k in ("useful","central","shape"):
        check(votes[k] == j["votes"][k][method], "group vote")
    effect = {}
    for k in metrics[0]:
        z = [r[k] for r in metrics]
        s = fsum(z)
        effect[k] = dict(mean=s/64, paired_group_se=stdev(z)/8,
                         omit_one_min=(s-max(z))/63, omit_one_max=(s-min(z))/63)
    by_family = {f:{k:sum(r[k] for r in rows) for k in counts[0]} for f,rows in family.items()}
    return dict(whole={k:sum(r[k] for r in counts) for k in counts[0]}, by_family=by_family,
                votes=votes, separate_central_and_shape=both, mean_improvement_m2=effect)


def build():
    key,j = read()
    results = {m:stats(key,j,m) for m in owner.METHODS}
    return dict(id="E026", phase="post_disclosure", groups=64, scenes_per_group=6,
                source=owner.sha((HERE/"receipt.json").read_bytes()), results=results)


if __name__ == "__main__":
    import sys
    check(sys.argv[1:] in ([],["--record"]), "arguments")
    result=build()
    data=(json.dumps(result,ensure_ascii=True,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"diagnostics.json"
    if sys.argv[1:]:
        put(path,data)
    check(path.read_bytes()==data,"post-disclosure results differ")
    print("verified",owner.sha(data))
    print(result["results"]["full"])
