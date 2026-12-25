"""Run after independent estimates are committed. Compare byte identity and cell values."""
from rebuild import (HERE,TREE,REP,REC,COPY,BASE,WORK,SEED,PKG,PUBLIC,REV,SEALED,blob,
                     roots,sha,emit,sp,call,lock,json,git)
from independent import F, METHODS
from csv import DictReader
from collections import Counter


def frozen():
    for key in ("estimate.json","groups.csv","estimated.csv","worlds.py","independent.py"):
        p = HERE/key
        assert p.read_bytes()==blob(p.relative_to(TREE).as_posix(),"HEAD")
    for p,raw in lock():
        assert (COPY/p).read_bytes()==raw
    est = json.loads((HERE/"estimate.json").read_bytes())
    assert est["exact_csv"]==sha((BASE/"independent.csv").read_bytes())
    assert est["aggregate_digest"]==sha((BASE/"totals.json").read_bytes())
    h,s = roots()
    assert sha((PUBLIC/"input.json").read_bytes())==h and sha((PKG/"prediction.json").read_bytes())==s
    return h,s


def run_score():
    h,s = frozen()
    sp.run(call("score",WORK,h,s,"--seed-hex",SEED),cwd=COPY,check=True)


def csv_rows(path):
    return list(DictReader(path.read_text("utf-8").splitlines()))


def compare():
    h,s = frozen()
    dest = WORK/"report"
    hashes = {}
    for k in ("trials.csv","tests.csv","aggregate.csv","summary.json","seed.hex"):
        got = (dest/k).read_bytes()
        canonical = blob(REC+"/"+k)
        hashes[k] = dict(bytes=len(got),original=sha(canonical),current=sha(got),same=got==canonical)
    assert all(p["same"] for p in hashes.values()),hashes
    print("file identity",len(hashes))
    ref = json.loads((dest/"summary.json").read_bytes())
    independent = json.loads((HERE/"estimate.json").read_bytes())
    assert ref["inputs_sha256"]==h and ref["predictions_sha256"]==s
    assert ref["files"]=={name:row["current"] for name,row in hashes.items() if name!="summary.json"}
    assert ref["cells"]==512*1089 and ref["groups"]==64 and ref["worlds"]==512
    assert ref["protected_checks"]=="passed" and ref["phase"]=="formal" and ref["id"]=="E011"
    assert ref["code"]==independent["package"]["code"]
    for k in ("H1","H2"):
        x,y = ref["tests"][k],independent["tests"][k]
        assert x["qualified"]==y["qualified"] and x["reject"]==y["reject"] and x["groups"]==64
        assert float(F(y["p"]))==x["probability"] and float(F(y["p_adjusted"]))==x["bonferroni"]
    assert ref["promote"]==all(independent["tests"][k]["reject"] for k in ("H1","H2"))
    stats = {}
    floatfields = {"mae_m","mse_m2","depth_error_m","max_harm_m","improvement_m","increment_m","motion"}
    def pair(rows,expected,keys,name):
        def tag(row):
            return tuple(str(row[k]) for k in keys)
        by = {tag(r):r for r in expected}
        assert len({tag(r) for r in rows})==len(rows)==len(by)==len(expected)
        counts = Counter()
        errors = {}
        exactflag = Counter()
        for row in rows:
            r = by[tag(row)]
            for k,cell in row.items():
                counts[k] += 1
                if k in floatfields:
                    exact = F(r[k])
                    diff = abs(F(cell)-exact)
                    errors[k] = max(errors.get(k,F()),diff)
                    # Diagnostic for floating output only. Counts and decisions require equality.
                    if diff > F(1,10**11):
                        raise ArithmeticError((name,tag(r),k,cell,exact,diff))
                    exactflag[k] += int(float(exact)==float(cell))
                else:
                    assert str(r[k])==cell,(name,tag(r),k,r[k],cell)
        stats[name]=dict(rows=len(rows),cells=sum(counts.values()),max_csv_difference={k:float(v) for k,v in errors.items()},
                         binary64_equal_to_rounded_exact=exactflag,counts=counts)
    pair(csv_rows(dest/"trials.csv"),[r for r in csv_rows(BASE/"independent.csv") if r["method"] in METHODS[:6]],
         ("group","scene","method"),"trials")
    pair(csv_rows(dest/"tests.csv"),csv_rows(HERE/"groups.csv"),("group",),"tests")
    agg = [r for r in json.loads((BASE/"totals.json").read_bytes()) if r["method"] in METHODS[:6]]
    pair(csv_rows(dest/"aggregate.csv"),agg,("scenes","method"),"aggregate")
    meta = []
    for rev,tag in [("ef10a20","protocol"),("b77ed16","freeze"),("7c85643","commitment"),
                     ("1b5f266","input"),(SEALED,"prediction"),(REV,"release")]:
        obj = git("rev-parse",rev).decode().strip()
        if meta:
            git("merge-base","--is-ancestor",meta[-1]["commit"],obj)
        meta.append(dict(stage=tag,commit=obj,date=git("show","-s","--format=%cI",obj).decode().strip()))
        if tag=="protocol":
            plan="06_实验与结果/protocols/E011_实施.md"
            assert blob(plan,obj)==blob(plan,REV)
        if tag in ("freeze","commitment","input","prediction"):
            for path,raw in lock():
                if path.endswith(("commitment.json","input.json","prediction.json")):
                    continue
                assert blob(path,obj)==raw,path
        if tag in ("commitment","input","prediction"):
            name=REP+"/"+tag+".json"
            assert blob(name,obj)==blob(name,REV)
    print(stats)
    emit("comparison.json",dict(files=hashes,equality=stats,ancestry=meta))


if __name__=="__main__":
    run_score()
    compare()
