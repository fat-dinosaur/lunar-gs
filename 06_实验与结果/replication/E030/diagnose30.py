"""Descriptive paired diagnostics added after reveal. No new fitting or hypotheses."""
from collections import Counter
import archive30 as a
from shape_gate import gate as g


def study():
    _,p,seeds=a.locks()
    tab=a.tabular.restore(a.TABLES,a.approved(p))
    pred,truth=[g.csv_rows(tab[k+".csv"]) for k in ("predictions","truth")]
    data=g.joint_rows(pred,truth)
    cut=p["thresholds"]
    output={"status":"post hoc","seeds_distinct":len(set(seeds)),
            "image_pairs_distinct":len(set(x["image"] for x in pred))}
    for rule in g.RULES:
        totals=Counter()
        flat=[]
        true=[]
        for j in range(g.CAL,g.CAL+g.TEST):
            count=[0,0]
            for t,q in data[j]:
                d=float(t["truth"])
                raw,s=g.values(q)[rule]
                z,f=g.active_actions(q,cut)[rule]
                point={"group":j,"slot":int(t["slot"]),"world":t["world"],
                       "turn":int(t["turn"]),"law":t["law"],"raw_m":raw,"score":s,
                       "reported_m":z,"fired":f}
                if not d:
                    flat.append(point)
                elif t["world"] in g.PRIMARY_CLASSES:
                    true.append(point)
                    count[int(t["turn"])]+=int(g.hit(z,d))
                    totals["hit"]+=int(g.hit(z,d))
                    totals["raw_hit"]+=int(g.hit(raw,d))
                    totals["rejected"]+=int(not f)
                    totals["lost_hit"]+=int(g.hit(raw,d) and not f)
                    totals["negative"]+=int(z<0)
                    totals["triggered_miss"]+=int(f and not g.hit(z,d))
                    totals["native_winner_nonconvergence"]+=int(rule.startswith("native") and not int(q["winner"]))
            totals["nominal"]+=count[0]
            totals["turned"]+=count[1]
            totals["turned_better"]+=int(count[1]>count[0])
            totals["turned_equal"]+=int(count[1]==count[0])
            totals["turned_worse"]+=int(count[1]<count[0])
        if not rule.startswith("native"):
            totals.pop("native_winner_nonconvergence")
        g.need(len(true)==len(flat)==2048 and totals["raw_hit"]-totals["lost_hit"]==totals["hit"]
               and totals["rejected"]+totals["triggered_miss"]+totals["hit"]==2048,"partition")
        output[rule]={"primary":dict(totals),"flat_max_abs_raw":max(flat,key=lambda x:abs(x["raw_m"])),
                      "flat_max_score":max(flat,key=lambda x:x["score"]),
                      "min_margin":min(abs(x["score"]-cut[rule]) for x in flat+true),
                      "flat_alerts":[x for x in flat if x["fired"]]}
    return output


if __name__=="__main__":
    path=a.HERE/"diagnostics.json"
    obj=study()
    a.tabular.put(path,g.json_bytes(obj))
    print("checked",len(g.RULES),"rules, unique observed pairs",obj["image_pairs_distinct"])
