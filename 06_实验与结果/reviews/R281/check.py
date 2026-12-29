"""Public arithmetic replay from CSV only, independent of the raw-data path."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1]/"records"
PAIRS = [s+"_"+l for s in "ABC" for l in ("30","270")]
ZONES = ["T","P","X","U","all"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(name, columns):
    rows = read(HERE/(name+".csv"))
    data = {tuple(r[c] for c in columns):r for r in rows}
    assert len(data)==len(rows)
    return data


def same(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-10), (x,y)


def add(row, parts, fields):
    for k in fields:
        if k.endswith("err_m"):
            same(row[k], math.fsum(float(x[k]) for x in parts))
        else:
            assert int(row[k])==sum(int(x[k]) for x in parts), (row,k)


def public():
    if not __debug__:
        raise RuntimeError("run without -O")
    keys = ["scope","item","zone"]
    methods = index("methods",keys)
    supply = index("supply",keys)
    blocks = index("blocks",["pair","block","zone"])
    bands = index("bands",["pair","top"])
    lamps = index("paired",["station","zone"])
    linked = index("lights",["station","zone","method"])
    assert tuple(map(len,(methods,supply,blocks,bands,lamps,linked)))==(420,540,25,36,15,105)
    status = json.loads((HERE/"audit.json").read_text("utf-8"))
    add(status["totals"],list(bands.values()),["q","n","fine","gross"])
    assert status["zero_bands"]==sum(r["n"]=="0" for r in bands.values())
    for r in read(REC/"E049"/"coverage.csv"):
        b = [row for (key,_),row in bands.items() if key==r["pair"]]
        assert len(b)==6
        add(dict(q=r["q"],n=r["fixed"]),b,["q","n"])
    scopes = {p:[p] for p in PAIRS}
    scopes.update({s:[p for p in PAIRS if p[0]==s] for s in "ABC"})
    scopes.update({l:[p for p in PAIRS if p.endswith("_"+l)] for l in ("30","270")})
    scopes["ALL"] = PAIRS
    for tab in (methods,supply):
        fields = list(next(iter(tab.values())))[3:]
        if tab is methods:
            fields = fields[:fields.index("pooled_mm")]
        for (s,m,z),row in tab.items():
            children = [tab[k,m,z] for k in scopes[s]]
            if s not in PAIRS:
                add(row,children,fields)
            if z=="all":
                add(row,[tab[s,m,x] for x in ZONES[:4]],fields)
            if tab is methods:
                for pre,den in [("","n"),("fine_","fine")]:
                    cost = pre+"err_m"
                    if int(row[den]):
                        same(row[pre+"pooled_mm"],1000*float(row[cost])/int(row[den]))
                    else:
                        assert row[pre+"pooled_mm"]==""
                    ratios = [float(c[cost])/int(c[den]) for c in children if int(c[den])]
                    assert len(ratios)==int(row[pre+"pairs"])
                    if len(ratios)==len(children):
                        same(row[pre+"equal_mm"],1000*math.fsum(ratios)/len(ratios))
                    else:
                        assert row[pre+"equal_mm"]==""
                assert int(row["orig"])==int(row["remain"])+int(row["rescued"])
                assert int(row["gross"])==int(row["remain"])+int(row["new"])
                assert int(row["delta"])==int(row["new"])-int(row["rescued"])
                assert int(row["new"])==int(row["fine_new"])+int(row["mid_new"])
                for c,g in [("n","all"),("orig","gross"),("fine","fine")]:
                    assert row[c]==supply[s,g,z]["n"]
            else:
                for u in ("px","m"):
                    old,both,new,gain,loss,net = (int(row[x+"_"+u]) for x in
                                                  ("old","both","T","gain","loss","net"))
                    assert new==both+gain and old==both+loss and net==new-old
                if m=="all":
                    add(row,[tab[s,g,z] for g in ("fine","mid","gross")],fields)
                if m=="gross":
                    for parts in (("rescued","both"),("big","outside")):
                        add(row,[tab[s,g,z] for g in parts],fields)
                if m=="big" and s in PAIRS:
                    add(row,[r for (k,_,x),r in blocks.items() if k==s and z==x],fields)
    for (s,z),r in lamps.items():
        for l in ("30","270"):
            key = s+"_"+l
            assert int(r["common"])+int(r["exclusive_"+l])==int(methods[key,"raw",z]["n"])
            for m in ("raw","photo","PC7","AS","AL","IL","BL"):
                line = linked[s,z,m]
                assert (r["common"],r["both_fine"])==(line["common"],line["both_fine"])
            g = int(r["both_gross"])+int(r["gross_"+l+"_only"])
            assert g==int(linked[s,z,"raw"]["gross_"+l])
            assert g+int(r["exclusive_gross_"+l])==int(methods[key,"raw",z]["orig"])
    checked = 0
    for e in (49,51,54,56):
        for r in read(REC/f"E0{e}"/"trials.csv"):
            k,m,g = r["pair"],r["mode"],r["layer"]
            if e==56:
                if m not in ("T","old","photo","raw","old_T"):
                    continue
                if (k,g,"all") in supply:
                    row = supply[k,g,"all"]
                elif (k,g,"all") in blocks:
                    row = blocks[k,g,"all"]
                else:
                    continue
                assert r["n"]==row["n"]
                for c,u in (("one","px"),("meter","m")):
                    if m=="old_T":
                        assert int(r[c])==int(row["old_"+u])+int(row["gain_"+u])
                    else:
                        assert r[c]==row[m+"_"+u]
            else:
                if e==49 and m=="raw" and r["view"]=="center":
                    method = {"sgbm":"raw","photo":"photo"}[r["init"]]
                elif e==51 and m=="PC" and r["init"]=="sgbm":
                    method = "PC7"
                elif e==54 and m in ("raw","IP","AS","AL","IL","BL"):
                    method = "PC7" if m=="IP" else m
                else:
                    continue
                if g not in ("all","fine"):
                    continue
                row = methods[k,method,"all"]
                assert row["n" if g=="all" else "fine"]==r["n"]
                same(row[("" if g=="all" else "fine_")+"equal_mm"],float(r["mae"])*1000)
                if g=="all":
                    assert r["gross"]==row["gross"] and r["lt20"]==row["lt20"]
                    if method!="photo":
                        assert r["new_gross"]==row["new"] and r["remain_gross"]==row["remain"]
                else:
                    assert r["gross"]==row["fine_new"]
            checked += 1
    assert checked==6*2*9+6*9*5+5*5
    rows = read(HERE/"bounds.csv")
    assert len(rows)==448
    for r in rows:
        if r["eq_outer_min"]:
            order = [float(r["eq_"+s]) for s in ("separate_min","outer_min","witness_min",
                                                  "witness_max","outer_max","separate_max")]
            assert order==sorted(order)
        if r["pool_min"]:
            assert float(r["pool_min"])<=float(r["pool_max"])
    print("Public totals, paired counts, envelope order and",checked,"original rows verified.")


if __name__=="__main__":
    public()
