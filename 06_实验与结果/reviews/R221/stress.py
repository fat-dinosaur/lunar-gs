"""Post hoc stress of every +1.6 m accepted error from either frozen gate."""
from pathlib import Path
import json
import csv
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import Trial,case,ROOT,MATS,LAWS


def run():
    with (ROOT/"five.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["mode"]=="big" and "up4" in (r["old"],r["new"])]
    res = []
    for r in rows:
        j = int(r["j"])
        ra = tuple(map(int,r["ratio"].split("_")))
        out = case(Trial(j,ra,"big",5),MATS.index(r["material"]),LAWS.index(r["law"]),
                   nodes=9,reverse=True)
        if not res:
            example = out
        w = [out["fits"][name][k] for k,name in enumerate(out["winners"])]
        res.append(dict(id=[j,r["ratio"],r["material"],r["law"]],
                        old=out["old"]["choice"],new=out["new"]["choice"],
                        old_base=r["old"],new_base=r["new"],
                        max_along=max(abs(t["x"][1]) for t in w),
                        max_ratio=max(w[2]["rec"][k]/out["runner"][k] for k in (0,1)),
                        max_back=max(w[2]["rec"]),winners=out["winners"]))
    info = {key:dict(Counter(x[key+"_base"]+"/"+x[key] for x in res)) for key in ("old","new")}
    print(len(res),info)
    return dict(stress=info,first=example,rows=res)


if __name__=="__main__":
    f = ROOT/"stress.json"
    payload = json.dumps(run(),allow_nan=False,indent=2,sort_keys=True)+"\n"
    if f.exists():
        if payload!=f.read_text(encoding="utf-8"):
            raise ValueError("changed stress")
    else:
        f.write_text(payload,encoding="utf-8",newline="")
