"""Public comparison of independently locked aggregates. No images, labels or GPU."""
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]/"05_算法代码/ellipsoid_gs"))
import archive80 as a

PEER="24ee5401d21b49eabdc646229a6f71494bf9c2fd5acc5736bacc589e7bd07346"
FIELDS=("complete_mae_mm","capped_mm","gt1_answered","missing","fail","conditional_mae_mm")


def compare():
    a.need(a.digest(D/"peer.json")==PEER,"peer lock")
    data=a.doc(D/"peer.json")
    products,_=a.assemble()
    a.need(all((a.HOME/k).read_bytes()==v for k,v in products.items()),"primary lock")
    main=a.doc(a.HOME/"summary.json")
    a.need(data["predictions_sha256"]==a.digest(a.HOME/"predictions.json") and
           data["eps_mm"]==a.EPS and len(data["rows"])==80 and len(data["pairs"])==71,"scope")
    rows=[r for s in a.SHEETS if s not in ("reach","kernels")
          for r in a.parse((D/("raw_"+s+".csv")).read_bytes())]
    get=a.validate(rows)
    reach={(r["part"],r["band"],r["scope"]):r for r in a.parse((D/"raw_reach.csv").read_bytes())}
    out=dict(mm=0,other=0,max_gap_mm=0.,different=[],supplementary=[])
    def eq(k,x,y,metric=False):
        if metric and x is not None and y is not None:
            out["mm"]+=1
            out["max_gap_mm"]=max(out["max_gap_mm"],abs(x-y))
            ok=abs(x-y)<=a.EPS
        else:
            out["other"]+=1
            ok=x==y
        if not ok:
            out["different"].append([k,x,y])
    def code(k):
        return "edge_fine" if k=="edge" else k if k in a.PRIMARY else "h_"+k
    for k,counts in data["n"].items():
        eq("count/"+k, counts,[get("keep",code(k),t)["n"] for t in a.BANDS])
    for key,row in data["rows"].items():
        def check(k,t,v):
            official=get(key,code(k),t)
            for field,x in zip(FIELDS,v,strict=True):
                eq("/".join((key,k,t,field)),x,official.get(field),field.endswith("_mm"))
        for j,t in enumerate(a.BANDS):
            eq(key+t+" hits",row["hits"][j],get(key,"fine",t)["fine_hits"])
            for k in ("main","tt","fine","edge","relief"):
                check(k,t,row[k][j])
        for k,v in row["six"].items():
            check(k,"pooled",v)
    fail={"edge":"edge_fine", "hits":"fine_hits"}
    for name in ("main","tt"):
        for k,v in zip(("missing","mae","cap","over","new"),("complete","raw","cap","bad","new")):
            fail[name+"."+k]=name+"_"+v
    for role,other in a.IMPACTS:
        item=data["pairs"][other]
        decision=main["comparisons"][role+"_vs_"+other]
        eq(other+" gates",sorted(fail.get(k,k) for k in item["failed"]),sorted(decision["failed"]))
        for j,k in enumerate(a.DETAIL):
            eq(other+k,item["gain"][j],decision["gains_mm"][k],True)
            if role!="guard":
                eq(other+k+" drift",item["above"][j],decision["gains_mm"][k]>main["drift_mm"][k]["maximum"]+a.EPS)
        for tindex,t in enumerate(a.BANDS):
            for k in ("tt","main","fine","edge"):
                rec=item["actual"][k][tindex]
                pair=get(role,code(k),t,"pair",other)
                obs=reach[other,t,code(k)]
                tag="/".join((other,k,t))
                eq(tag+" cells",rec[:3],[pair[x] for x in ("both","added","lost")])
                eq(tag+" errors",rec[8:10],[pair["better"],pair["worse"]])
                if k=="edge":
                    if pair["both"]==pair["n"]:
                        eq(tag+" either",rec[3],obs["changed"])
                    eq(tag+" reversals",rec[11:],[pair["edge_reversal"],pair["both_better_harm"]])
                    if rec[10]!=pair["edge_reversal_exact"]:
                        out["supplementary"].append([tag,rec[10],pair["edge_reversal_exact"]])
                else:
                    eq(tag+" raw",rec[3],obs["changed"])
                    eq(tag+" large",rec[6],obs["large"])
                    eq(tag+" opacity",rec[7],obs["alpha_only"])
                    eq(tag+" cell",rec[4],obs["changed"]+obs["add_full"]+obs["loss_full"])
                    eq(tag+" quality",rec[10:],[pair[k] for k in ("gained_fine","lost_fine","introduced_gt1m")])

    for j,k in enumerate(a.DETAIL):
        eq(k,data["drift_mm"][j],main["drift_mm"][k]["maximum"],True)
        for i in a.BLOCKS:
            eq(k+str(i),data["keep_abs_mm"][i][j],main["drift_mm"][k]["blocks"][i],True)
    gates=data["gates"]
    eq("initial",gates["initial"],dict(main["starts_against"],primary=main["initial_both"]))
    for i in a.BLOCKS:
        values={}
        for key in a.TRAIN:
            if key=="guard":
                continue
            d=main["comparisons"][a.block(i,"guard")+"_vs_"+a.block(i,key)]
            values[key]=d["passed"] and all(d["gains_mm"][k] is not None and
                         d["gains_mm"][k]>main["drift_mm"][k]["maximum"]+a.EPS for k in a.DETAIL)
        values["both_keep"]=i in main["vs_keeps"]["guard"]["accepted_blocks"]
        values["primary"]=i in main["required"]["accepted_blocks"]
        eq("block "+str(i),gates["blocks"][str(i)],values)
    eq("joint decision",gates["final_primary"],main["terminal_all"])
    return out


if __name__=="__main__":
    report=compare()
    if sys.argv[1:]==["--save"]:
        with (D/"cross.json").open("xb") as f:
            f.write(a.binary(report))
    else:
        a.need(not sys.argv[1:] and a.doc(D/"cross.json")==report,"reproduction")
    print("mm",report["mm"],"discrete",report["other"],"max",report["max_gap_mm"],
          "extra",len(report["supplementary"]))
    a.need(not report["different"],"mismatch preserved in cross.json")
