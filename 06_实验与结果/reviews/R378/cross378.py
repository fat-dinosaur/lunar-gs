"""Public cross-check of two independently produced aggregate records, no data access."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"05_算法代码/ellipsoid_gs"))
import archive76 as ar


def method(k):
    return k[:-1]+"_init" if k.endswith("0") and not k.endswith("30") else k[:-2]+"_final"


def compare():
    independent=ar.doc(HERE/"independent/audit.json")
    record=ar.doc(ar.HOME/"summary.json")
    manifest=ar.doc(ar.HOME/"manifest.json")
    for name,d in manifest["outputs"].items():
        ar.need(ar.digest(ar.HOME/name)==d,"changed output")
    ar.need(ar.digest(ar.HOME/"predictions.json")==independent["lock_sha256_lf"],"seal")
    ix={tuple(v[k] for k in ar.ID):v for v in ar.parse((ar.HOME/"trials.csv").read_bytes())}
    counts, mm, changes = 0, [], 0

    def check(x,y,where):
        nonlocal counts
        if isinstance(x,float) and isinstance(y,(float,int)):
            delta=abs(x-y)
            ar.need(delta<=ar.EPS,where)
            mm.append(delta)
        else:
            ar.need(x==y,where)
        counts+=1

    def scope(k):
        return {"x4f":"edge_fine", **{i[2:]:i for i in ar.DIRS}}.get(k,k)

    for key,tabs in {**independent["rows"],"flat":independent["flat"]}.items():
        a="flat" if key=="flat" else method(key)
        for band,t in tabs.items():
            if band=="roundtrip":
                changes+=sum(t.values())
                continue
            for name,summary in t.items():
                k=scope(name)
                orig=ix["score",a,"pooled" if band=="all" else band,k,"all"]
                for tag,value in summary.items():
                    stat={"full_mm":"complete_mae_mm", "gt1":"gt1_answered",
                          "conditional_mm":"conditional_mae_mm","hits":"fine_hits"}.get(tag,tag)
                    check(value,orig.get(stat),"/".join((a,band,k,tag)))

    for key,comparison in independent["comparisons"].items():
        u,v=key.split("_")
        a=method(u)
        b=method(u[:-2]+v if v=="0" else v)
        label=a+"_vs_"+b
        desc=record["comparisons"][label]
        check(comparison["passed"],desc["passed"],label)
        for name,vals in comparison["paired"].items():
            k=scope(name)
            p=ix["pair",a,"pooled",k,b]
            for tag,value in vals.items():
                if tag=="common_capped_gain_mm":
                    check(value,p["paired_gain_mm"]*p["n"]/p["both"] if p["both"] else None,label)
                    continue
                stat={"new_gt1":"introduced_gt1m","fixed_gt1":"fixed_gt1m",
                      "added_gt1":"new_gt1m","common_gain_mm":"raw_shared_gain_mm",
                      "paired_capped_gain_mm":"paired_gain_mm"}.get(tag,tag)
                check(value,p.get(stat),label+"/"+k+"/"+tag)
            x=ix["score",a,"pooled",k,"all"]
            y=ix["score",b,"pooled",k,"all"]
            check(comparison["full_gain_mm"][name],ar.gain(x,y),label)
            check(comparison["capped_gain_mm"][name],ar.gain(x,y,"capped_mm"),label)
        check(comparison["nonworse_endpoints_worse_x4f"],
              ix["pair",a,"pooled","edge_fine",b]["edge_reversal_exact"],label+"/edge")

    for k,d in independent["drift_mm"].items():
        check(d,record["drift_mm"][scope(k)],"drift")
    for k,v in independent["stability"].items():
        dest=record["stability"][k]
        check(v["stable_pass"],dest["stable"],k)
        check(v["gate_agreement"],dest["same_decision"],k)
        for key,flag in v["both_exceed_drift"].items():
            check(flag,dest["beyond_both"][scope(key)],k)
    return dict(checks=counts, differences_mm=len(mm), max_diff_mm=max(mm), roundtrip_changes=changes,
                methods=len(independent["rows"]), pairs=len(independent["comparisons"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=Path)
    cli.add_argument("--polar",type=Path)
    opt=cli.parse_args()
    if opt.run is not None or opt.polar is not None:
        ar.need(opt.run is not None and opt.polar is not None, "both paths required")
        sys.path.insert(0,str(HERE))
        import score378 as scorer
        table=ar.table(scorer.evaluate(opt.run,opt.polar))
        ar.need(table==(ar.HOME/"trials.csv").read_bytes(),"fresh table mismatch")
        print("E076 sealed measurements match")
    print(json.dumps(compare(),sort_keys=True))
