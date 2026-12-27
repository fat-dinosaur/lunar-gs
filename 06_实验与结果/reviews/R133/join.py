"""R133. Arithmetic on disclosed rows only. No inference over paired scenes."""
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import quantiles
import sys

HERE = Path(__file__).resolve().parent
REV = HERE.parent
EXP = REV.parent
FILES = {
    "scores": EXP / "replication/E027/tables/scenes_01.csv",
    "products": REV / "R123/rays.csv",
    "stop": REV / "R124/guard.csv",
    "truth": REV / "R124/finite.csv",
    "gap": REV / "R125/witness.csv",
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def keyed(name, *fields):
    with FILES[name].open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {tuple(r[k] for k in fields): r for r in rows}
    require(len(rows) == len(table), "duplicate " + name)
    return table


def distribution(rows):
    cuts = {}
    for key, levels in (("loss_mm", [.1, .5, 1, 2, 5]), ("loss_pct_A", [1, 5, 10])):
        data = [r[key] for r in rows]
        if not data:
            cuts[key] = None
            continue
        qt = quantiles(data, n=4, method="inclusive") if len(data)>1 else data*3
        cuts[key] = dict(five=[min(data), *qt, max(data)],
                         at_least={str(level): sum(x >= level for x in data) for level in levels})
    return dict(scenes=len(rows), groups=len({r["group"] for r in rows}), **cuts)


def compute():
    scores = keyed("scores", "case", "method")
    require(len(scores)==3072, "score count")
    cases = sorted({k for k,m in scores})
    require(len(cases)==768, "case count")
    def gain(r, p):
        return {k: float(p[k])-float(r[k]) for k in ("h","d","p","l")}
    def useful(r, p):
        delta = gain(r,p)
        return all(delta[k] > 1e-8 and delta[k] >= .01*float(p[k]) for k in ("h","d"))
    moves, all_pressure, stop, gap, bad = [], [], set(), set(), []
    paired = Counter()
    cells = Counter()
    panel = set()
    for case in cases:
        p,f,s,g = (scores[case,m] for m in ("plane","full","strict","signed"))
        for name in ("family","regime","group","a"):
            require(len({r[name] for r in (p,f,s,g)})==1, (case,name))
        group = int(f["group"])
        fam, env = f["family"], f["regime"]
        ident = (group, fam, env)
        require(ident not in panel, ident)
        panel.add(ident)
        for r in (s,f):
            require(useful(r,p)==bool(int(r["useful"])), ("whole",case))
            require(abs(float(r["l"])-float(r["p"])-float(r["c"])**2)<1e-12,case)
        if env=="stress":
            all_pressure.append(group)
            gains = gain(s,p)
            a,b,b0 = (float(s["a"]),float(s["b"]),float(p["b"]))
            changes = (gains["h"], gains["d"], b-b0, abs(b0-a)-abs(b-a))
            bounds = tuple(float(s[k]) for k in ("lb_h","lb_d","B_gain_lb_m","amp_gain_lb_m"))
            require(min(changes) >= -1.e-10 and max(i-j for i,j in zip(bounds,changes)) <= 1.e-10,
                    ("H1 failure, zero-event formula inapplicable",case))
            if int(s["action"]):
                moves.append(group)
        if env=="nominal" or fam=="smooth":
            continue
        if not int(s["action"]):
            stop.add(case)
            if s["why"]=="gap":
                gap.add(case)
        paired["both" if useful(f,p) and useful(s,p) else
               "full_only" if useful(f,p) else "strict_only" if useful(s,p) else "neither"] += 1
        if not useful(f,p):
            continue
        a,b,b0 = float(f["a"]),float(f["b"]),float(p["b"])
        da = abs(b0-a)-abs(b-a)
        dl = gain(f,p)["l"]
        tag = lambda x: "improved" if x>0 else "worse" if x<0 else "equal"
        cells[tag(da)+"/"+tag(dl)] += 1
        loss = 0 <= b < b0 <= a and gain(f,p)["p"] < -1.e-8
        require(loss==bool(int(f["lossy"])), ("attenuation",case))
        if loss:
            bad.append(dict(case=case, group=group, family=fam, regime=env,
                            loss_mm=(b0-b)*1000, loss_pct_A=(b0-b)/a*100,
                            error_increase_mm=-da*1000, shape_gain_m2=dl))
    require(len(all_pressure)==256 and len(set(all_pressure))==64, "pressure")
    require(sum(paired.values())==384 and len(bad)==83, "scope")
    ids={r["case"] for r in bad}
    rays=keyed("products","case")
    require(len(rays)==384 and {k for (k,),r in rays.items() if int(r["obstructed"])}==ids, "R123")
    guard=keyed("stop","case")
    require({k for k, in guard}==stop and len(stop)==342, "stop")
    require(all(guard[k,]["why"]==scores[k,"strict"]["why"] for k in stop), "stop reasons")
    require({guard[k,]["why"] for k in ids}=={"risk"}, "attenuated stops outside risk stage")
    truth=keyed("truth","case","target")
    require(len(truth)==3*len(stop) and set(truth)=={(k,t) for k in stop for t in ("joint","pct","mm")},
            "R124")
    joint={k for k in stop if truth[k,"joint"]["status"]=="yes"}
    barrier=keyed("gap","case")
    require(len(barrier)==26 and {k for (k,),r in barrier.items() if r["state"]=="blocked"}==gap,"R125")
    require(len(moves)==len(set(moves))==30, "action counts")
    out = dict(files={k:sha256(f.read_bytes()).hexdigest() for k,f in FILES.items()},
               whole_384=dict(paired), absolute_amplitude_and_shape_vs_plane=dict(cells),
               strict_attenuation=distribution(bad),
               by_stratum={f+"/"+e:distribution([r for r in bad if (r["family"],r["regime"])==(f,e)])
                           for f,e in sorted({(f,e) for _,f,e in panel if f!="smooth" and e!="nominal"})},
               overlap={"stopped":len(stop & ids),"blocked_gap":len(gap & ids),
                        "joint_truth_feasible":len(joint),"joint_and_attenuated":sorted(joint & ids)},
               pressure={"all_groups":64,"groups_acting":len(set(moves)),
                         "failures":0,"all_upper95":1-.05**(1/64),
                         "acting_upper95_posthoc":1-.05**(1/len(set(moves)))})
    return json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n"


if __name__=="__main__":
    result=compute()
    if sys.argv[1:]==["--check"]:
        require((HERE/"effect.json").read_text("ascii")==result,"record differs")
        print("R133 all input hashes, counts and quantiles reproduced")
    elif sys.argv[1:]==["--create"]:
        with (HERE/"effect.json").open("x",encoding="ascii",newline="\n") as f:
            f.write(result)
    else:
        print(result,end="")
