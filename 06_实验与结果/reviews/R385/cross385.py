"""Compare two locked paths. Public summaries only. Never change a score on a disagreement."""
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[2]/"05_算法代码/ellipsoid_gs"))
import archive77 as ar


def compare():
    need = ar.need
    need(ar.digest(D/"peer.json")=="e9a7aa1e882d45ebffcc79662bcb5299758294b090835e0e6dc2d1263c8e3eb1",
         "independent lock")
    peer = ar.doc(D/"peer.json")
    home = ar.HOME
    need(peer["predictions_sha256"]==ar.digest(home/"predictions.json"), "prediction")
    files, _ = ar.assemble()
    need(all(data==(home/key).read_bytes() for key,data in files.items()), "main lock")
    core = ar.doc(home/"summary.json")
    ix = ar.validate([r for s in ar.SHEETS for r in ar.parse((D/("raw_"+s+".csv")).read_bytes())])
    summary = dict(metrics=0, discrete=0, max_diff_mm=0., mismatches=[], exact_reversal={})
    def eq(k,v,w,continuous=False):
        if continuous:
            summary["metrics"] += 1
            d = abs(v-w)
            summary["max_diff_mm"] = max(summary["max_diff_mm"], d)
            ok = d <= ar.EPS
        else:
            summary["discrete"] += 1
            ok = v == w
        if not ok:
            summary["mismatches"].append([k,v,w])

    fields = dict(fine="fine", edge="edge_fine", main="main", tt="tt", relief="relief")
    for name,values in peer["n"].items():
        for band,v in zip(ar.BANDS,values,strict=True):
            eq("n "+name+band,v,ix("keep",fields.get(name,"h_"+name),band)["n"])
    need(len(peer["rows"])==59 and len(peer["pairs"])==100,"independent row count")
    for a,row in peer["rows"].items():
        for k,scope in fields.items():
            orig = ix(a,scope)
            for field,v in zip(("complete_mae_mm","capped_mm","gt1_answered","missing"),row[k],strict=True):
                eq(a+k+field,v,orig[field],field.endswith("_mm"))
        eq(a+" hits",row["hits"],ix(a,"fine")["fine_hits"])
        for k,v in zip(peer["columns"]["six_cap"],row["six_cap"],strict=True):
            eq(a+k,v,ix(a,"h_"+k)["capped_mm"],True)
        for band,stats in zip(ar.BANDS[1:],row["bands"],strict=True):
            for scope,v in zip(fields.values(),stats,strict=True):
                field = "capped_mm" if scope=="relief" else "complete_mae_mm"
                eq(a+scope+band,v,ix(a,scope,band)[field],True)

    names = {"hits":"fine_hits","edge":"edge_fine"}
    for prefix in ("main","tt"):
        for k,j in (("mae","raw"),("over","bad"),("cap","cap"),("complete","complete"),("new","new")):
            names[prefix+"."+k] = prefix+"_"+j
    aliases, same = [], []
    for key,item in peer["pairs"].items():
        a,b = key.split("/")
        tag = a+"_vs_"+b
        if tag not in core["comparisons"]:
            need(b=="keep" and core["equivalent"][a.split("_")[0]+"_legacy"]=="keep","alias")
            if a.endswith("_legacy"):
                need(core["cases"][a]==core["cases"][b],"identity")
                eq(key,item,dict(gain=[0,0],new=[0,0],common_edge=47778,above=None,
                                 reversal=[0,0,0],failed=["fine","edge"]))
                same.append(key)
                continue
            b = a.split("_")[0]+"_legacy"
            tag = a+"_vs_"+b
            aliases.append(key)
        check = core["comparisons"][tag]
        pair = lambda k:ix(a,k,"pooled","pair",b)
        eq(key+" failures",sorted(names.get(k,k) for k in item["failed"]),sorted(check["failed"]))
        for k, v in zip(ar.DETAIL,item["gain"],strict=True):
            eq(key+k,v,check["gains_mm"][k],True)
        if item["above"] is not None:
            eq(key+" crossing", item["above"],
               [check["gains_mm"][k]>core["drift_mm"][k]["maximum"]+ar.EPS for k in ar.DETAIL])
        eq(key+" severe",item["new"],[pair(k)["introduced_gt1m"]+pair(k)["new_gt1m"] for k in ("main","tt")])
        eq(key+" common",item["common_edge"],pair("edge_fine")["both"])
        e = check["edge"]
        eq(key+" reversal",item["reversal"][1:], [e["edge_reversal"],e["both_better_harm"]])
        # Extra diagnostic, not a gate. Only the peer uses zero tolerance on edge harm here.
        if item["reversal"][0]!=e["edge_reversal_exact"]:
            summary["exact_reversal"][key]=[item["reversal"][0],e["edge_reversal_exact"]]

    for j,k in enumerate(ar.DETAIL):
        eq(k, peer["drift_mm"][j], core["drift_mm"][k]["maximum"],True)
        for i in ar.BLOCKS:
            eq(k+str(i), peer["keep_abs_mm"][i][j], core["drift_mm"][k]["blocks"][i], True)
    for name, counts in peer["blocks_passed"].items():
        role, target = name.split("/")
        obj = core["vs_keeps"][role] if target=="better_keep" else core["vs_stable"][role.split("_")[0]]
        passed = set.intersection(*(set(v) for v in obj["protected"].values()))
        eq(name,counts,[len(passed),*(len(obj["above_noise"][k]) for k in ar.DETAIL),len(obj["accepted_blocks"])])
    summary.update(aliases=sorted(aliases),identities=sorted(same))
    return summary


if __name__=="__main__":
    report = compare()
    if sys.argv[1:]==["--save"]:
        with (D/"cross.json").open("xb") as f:
            f.write(ar.binary(report))
    else:
        ar.need(not sys.argv[1:] and ar.doc(D/"cross.json")==report, "cross report")
    print(report["metrics"], report["discrete"], report["max_diff_mm"], len(report["exact_reversal"]))
    ar.need(not report["mismatches"], "differences in cross.json")
