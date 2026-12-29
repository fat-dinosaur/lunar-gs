"""Cross-check only after the independent reconstruction. Works without private arrays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from source import HERE, RECORDS, load_csv, check


def lookup(rows,*fields):
    out = {tuple(r[f] for f in fields):r for r in rows}
    check(len(out)==len(rows),"duplicate IDs")
    return out


def compare(base,bridge):
    r235 = lookup(load_csv(HERE.parent/"R235"/"table.csv"),"view","method","start")
    pc = lookup(load_csv(RECORDS/"E051"/"trials.csv"),"pair","init","mode","layer")
    errs,pcs = [],[]
    for r in base:
        if r["start"] in ("both","only"):
            continue
        for prefix,method in (("S","original"),("H","H")):
            v = r235[r["view"],method,r["start"]]
            check(int(v["n"])==int(r["n"]),r["view"],method,"n")
            for a,b in (("gt1m","err_gt1m"),("le100mm","err_le100mm"),("le1px","d_le_px")):
                check(int(r[prefix+"_"+a])==int(v[b]),method,a)
            for field in ("mae_mm","median_mm","p95_mm"):
                errs.append(abs(float(r[prefix+"_"+field])-float(v[field])))
    for r in bridge:
        if r["start"] in ("both","only"):
            continue
        v = pc[r["view"],"sgbm","PC",r["start"]]
        for a,b in (("n","n"),("skip","skip"),("not_moved","stationary"),("limit","limit"),
                    ("pc_gt1m","gross"),("pc_le20","lt20")):
            check(int(r[a])==int(v[b]),r["view"],a)
        pcs.append(abs(float(r["pc_mae_mm"])-1000*float(v["mae"])))
    check(len(errs)==144 and len(pcs)==24 and max(errs+pcs)<1e-6,"float mismatch")
    print("R235: 48 rows, E051: 24 rows. Max displayed mm differences",max(errs),max(pcs))


if __name__=="__main__":
    compare(load_csv(HERE/"baseline.csv"),load_csv(HERE/"bridge.csv"))
