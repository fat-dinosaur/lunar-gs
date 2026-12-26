"""Strict E014 decision ledger. Two rational algorithms. Preserve old FP decisions."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import json
import sys

from jackson_image.contract import checked, require, sha, encode
from jackson_score.lock import put, preflight, READINGS, APPROVAL, SEAL, EX
from jackson_score.population import METHODS, ORBITS, public, design, read, observations, references
from jackson_score.score import PAIRINGS, score

R046=EX/"reviews/R046"
sys.path.insert(0,str(R046))
import recount


def metadata():
    _,order,_,_=design()
    return order,[(int(e["a"].split("/")[0]),e["window"],e["a"],e["b"],
                   int(e["weight_denominator"]),int(e["bin15"]))
                  for e in read("edges") if e["kind"]=="same"]


def exact(rows,records,edges,extension):
    """Endpoint floats as exact ratios. Integrate clipped errors, including all rejections."""
    beams={b["key"]:b for r in rows for b in r["spots"]}
    refs={r["local_id"]:r["relative_mm"] for r in records}
    out={}
    for mask in ("common6","common"):
        names=METHODS[:6] if mask=="common6" else METHODS
        costs={m:{i:F() for i in ORBITS} for m in names}
        mass={i:F() for i in ORBITS}
        for orbit,site,a,b,d,sector in edges:
            x,y=beams[a][mask],beams[b][mask]
            if x["disc_full"] and y["disc_full"] and refs[a] is not None and refs[b] is not None:
                mass[orbit]+=F(1,d)
                measured=F(refs[b]-refs[a],1000)
                for m,u,v in zip(names,x["disc_m"],y["disc_m"],strict=True):
                    costs[m][orbit]+=min(5,abs(F(v)-F(u)-measured))/F(d)
            else:
                for m in names:
                    costs[m][orbit]+=F(5,d)
        cover=sum(mass.values())
        enough=cover>=F(1,2) and min(mass.values())>0
        for domain,b,a in PAIRINGS:
            if domain!=mask:
                continue
            gains={i:costs[b][i]-costs[a][i] for i in ORBITS}
            loo=[sum(v for o,v in gains.items() if o!=i)*F(16,15) for i in ORBITS]
            g=sum(gains.values())
            item=dict(net_m=g,coverage=cover,orbits=sum(w>0 for w in mass.values()),
                leave_one_m=loo,orbit_gain_m=[16*x for x in gains.values()],
                orbit_coverage=[16*x for x in mass.values()],
                passes=enough and g>F(1,100) and min(loo)>0,
                reverse_passes=enough and g<F(-1,100) and max(loo)<0,
                potential_low_m=g-5*(1-cover),potential_high_m=g+5*(1-cover))
            out[b+"_vs_"+a]=item
    flags={k:v["passes"] for k,v in out.items() if k!="prior_vs_gs"}
    return out,dict(flags=flags,extension=extension,all_pass=extension and all(flags.values()))


def verify(rows,records,order,edges,extension):
    audit=recount.recount(rows,records,extension=extension,order=order,expected_edges=edges)
    pairs,secondary=exact(rows,records,edges,extension)
    require(pairs==audit["pairs"] and secondary==audit["secondary"],"rational decisions disagree")
    return audit


def tree(x,exact=False):
    if isinstance(x,F):
        return str(x) if exact else float(x)
    if isinstance(x,(list,tuple)):
        return [tree(a,exact) for a in x]
    if isinstance(x,dict):
        return {k:tree(v,exact) for k,v in x.items()}
    return x


def rehearse(pred,job):
    index,rows=public(SEAL,pred)
    require(index["job_sha256"]==job,"wrong job")
    order,edges=metadata()
    return tree(recount.rehearse(rows,order=order,expected_edges=edges))


def formal(expected):
    delivery=checked(READINGS,expected)
    approval=checked(APPROVAL,delivery["approval_sha256"])
    lock,gate=preflight(approval["freeze_sha256"])
    require(approval["n"]==436 and approval["reviewer"]=="R041" and delivery["n"]==3148,
            "wrong population")
    pred,job=(approval[k+"_sha256"] for k in ("prediction","job"))
    idx,rows=public(SEAL,pred)
    require(idx["job_sha256"]==job and idx["job"]["freeze_sha256"]==approval["freeze_sha256"]
            and idx["job"]["prediction"]==lock["prediction"],"job mismatch")
    raw={f.name:f.read_bytes() for f in SEAL.iterdir()}
    other=recount.read_seal(raw,prediction_sha256=pred,job_sha256=job)
    require(rows==other,"independent parsing")
    order,edges=metadata()
    records=delivery["references"]
    _,eligible,_,_=observations(rows)
    _,why=references(order,eligible,records)
    require(why==delivery["reasons"],"reference reasons")
    ext=gate["extension_pass"]
    strict=verify(rows,records,order,edges,ext)
    _,fp,_=score(rows,records,ext)
    diff={}
    for key,item in strict["pairs"].items():
        group="common6" if key=="prior_vs_gs" else "common"
        original=fp["groups"]["same_disc"][group]["pairs"][key]["5"]
        diff[key]=dict(net_error_m=float(F(original["net_m"])-item["net_m"]),
                       changed=[s for s in ("passes","reverse_passes") if item[s]!=original[s]],
                       passes=original["passes"],reverse_passes=original["reverse_passes"])
    return dict(id="E014",prediction_sha256=pred,job_sha256=job,references_sha256=expected,
                fp_comparison=diff,display=tree(strict),exact=tree(strict,True))


def test():
    import synthetic
    tables=synthetic.metadata()
    order,edges=synthetic.frame(tables)
    for case in ("tie","tie_reverse","tie_secondary","loo","lower","higher","full",
                 "no_reference","arbitrary","lost_orbit","only_point","six_only","cap","reverse"):
        rows,records=synthetic.packet(case,tables)
        a=verify(rows,records,order,edges,True)
        r=a["primary"]
        if case in ("tie","tie_reverse","tie_secondary","loo","lower"):
            require(not (r["passes"] or r["reverse_passes"] or a["secondary"]["all_pass"]),
                    "strict boundary")
        if case=="higher":
            require(r["passes"],"one ulp above")
        if case=="tie":
            require(r["net_m"]==F(1,100),"exact gain")
        if case=="loo":
            require(min(r["leave_one_m"])==0,"exact omitted orbit")
        if case=="full":
            b=verify(rows,records,order,edges,False)
            require(not b["secondary"]["all_pass"],"no extension")
    print("two exact algorithms agree on 14 full-size fixtures and an extension veto")


if __name__=="__main__":
    parser=ArgumentParser(allow_abbrev=False)
    commands=parser.add_subparsers(dest="action",required=True)
    commands.add_parser("test")
    r=commands.add_parser("rehearse")
    r.add_argument("prediction")
    r.add_argument("job")
    r.add_argument("save",type=Path)
    q=commands.add_parser("score")
    q.add_argument("pin")
    q.add_argument("save",type=Path)
    args=parser.parse_args()
    if args.action=="test":
        test()
    elif args.action=="rehearse":
        print("rehearsal",put(args.save,encode(rehearse(args.prediction,args.job))))
    else:
        print("exact",put(args.save,encode(formal(args.pin))))
