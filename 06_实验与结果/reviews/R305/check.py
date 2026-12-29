"""Public consistency checks on R305 aggregates and the E059 raw trial columns."""
import csv
import json
import hashlib
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = [f"{s}_{l}" for s in "ABC" for l in ("30","270")]


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def grouped(name,cols):
    rows = read(HERE/(name+".csv"))
    out = {tuple(row[k] for k in ("pair",*cols)):row for row in rows}
    assert len(out)==len(rows)
    for idx,row in out.items():
        if idx[0]!="ALL":
            continue
        parts = [out[(pair,*idx[1:])] for pair in PAIRS]
        for k,v in row.items():
            if k in ("pair",*cols) or k.endswith("mae_mm") or k.startswith("H32_p"):
                continue
            if k.endswith("sum_m") or k=="shift_sum_px":
                assert math.isclose(float(v),sum(float(x[k]) for x in parts),rel_tol=1e-12,abs_tol=1e-9)
            else:
                assert int(v)==sum(int(x[k]) for x in parts),(idx,k)
    return out


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    j = json.loads((HERE/"seal.json").read_text("utf-8"))
    for k,name in (("plan","PLAN.md"),("implementation","predict.py")):
        assert hashlib.sha256((HERE/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==j[k]
    assert len(j["ranges"])==9 and sorted(j["maps"])==sorted(PAIRS)
    for group in j["maps"].values():
        assert set(group)==set(j["ranges"])
        assert all(len(bytes.fromhex(d))==32 for v in group.values() for d in v.values())
    t = grouped("transition",("area","domain","arm"))
    e = grouped("edge",("area","domain","arm"))
    p = grouped("pathways",("area","domain"))
    a = grouped("agreement",("area","low","origin"))
    s = grouped("sad",("area","origin"))
    f = grouped("followup",("area",))
    g = grouped("peak",())
    assert [len(z) for z in (t,e,p,a,s,f,g)]==[378,336,42,168,126,21,7]
    checked = 0
    for row in read(HERE.parents[1]/"records/E059/trials.csv"):
        if row["method"]=="raw" and row["pair"] in PAIRS:
            key = (row["pair"],row["area"],"fixed")
            b = t[*key,"base"]
            for k,v in (("q","q"),("n","n"),("n_f","fine"),("n_g","gross"),("limit65","low_gross")):
                assert row[k]==b[v]
            assert row["at64"]==p[key]["at64"]
            for k,v in (("mae_mm","old_mae_mm"),("mae_f_mm","old_fine_mae_mm")):
                assert math.isclose(float(row[k]),float(b[v]),rel_tol=1e-12)
            checked += 1
    assert checked==18
    for idx,r in t.items():
        z = lambda key:int(r[key])
        assert z("n")==z("lost")+z("overlap") and z("covered")==z("overlap")+z("added")
        assert z("gross")==z("remain")+z("lost_gross")+z("rescued")
        assert z("lost")==sum(z(k) for k in ("band","sgbm","left","bounds","right"))
        assert z("pair_gross")==z("remain")+z("new")
        assert z("failure_delta")==z("lost")+z("pair_gross")-z("gross")
        assert z("fine")==z("fine_kept")+z("fine_lost")
        if idx[2]=="nine":
            assert z("n")==z("overlap")==int(t[*idx[:2],"fixed",idx[3]]["nine"])
        for x in ("old","new"):
            assert math.isclose(1000*float(r[x+"_sum_m"])/z("overlap"),
                                float(r[x+"_mae_mm"]),rel_tol=1e-12)
    for idx,r in e.items():
        assert int(r["n"])==sum(int(r[k]) for k in ("follow","other","stable","missing"))
        assert int(r["n"])==sum(int(r[k]) for k in ("gross","rescued","missing"))
        assert r["n"]==p[idx[:3]]["n"]
        assert int(r["follow_gross"])+int(t[idx]["edge_from_nonedge"])==int(t[idx]["low_gross"])
    for idx,r in p.items():
        assert int(r["n"])==sum(int(r[k]) for k in ("follow","stable_bad","rest_live",
                                                    "one_missing","both_missing"))
        if idx[2]=="fixed":
            assert r["n"]==s[*idx[:2],"total"]["n"]==f[idx[:2]]["n"]
            assert r["both_live"]==f[idx[:2]]["H_both"]
    print("54 maps indexed, 18 old E059 rows matched, totals and transitions checked")


if __name__=="__main__":
    main()
