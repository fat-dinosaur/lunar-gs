"""Check certificates over the rationals; no NumPy, inference or optimization required."""
from fractions import Fraction as Q
import csv
import io
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"R124"
PUB=HERE.parents[1]/"replication/E027"
COUNT=26
D=1<<22  # optional dyadic auxiliary vectors; never an action constraint
U=10**18


def binary(x):
    return Q.from_float(float(x))


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def positive(G):
    # Schur complements in exact arithmetic. A zero pivot requires a zero row.
    assert len(G)==6 and all(len(r)==6 for r in G)
    assert G==[list(r) for r in zip(*G)]
    while G:
        a=G[0][0]
        v=G[0][1:]
        assert a>=0 and (a or not any(v))
        G=[[G[i+1][j+1]-(s*t/a if a else 0) for j,t in enumerate(v)]
           for i,s in enumerate(v)]


def test(G,ell,L,v):
    """Return signed inequalities, not just a decision."""
    assert len(ell)==5 and len(v)==6 and L>=0
    inner=[dot(row,v) for row in G]
    u=[i-e for i,e in zip(inner[1:],ell,strict=True)]
    R=dot(v,inner)
    C=inner[0]
    assert R>=0
    delta=C-max(R,L)
    norm=sum(map(abs,v))
    # A uniform perturbation rho on each Gram entry, each slope, and the energy.
    # Bounds also preserve the stronger R>L property of the old search.
    assert norm>0
    radius=min(min(u)/(1+norm),(C-R)/(norm+norm*norm),(R-L)/(1+norm*norm))
    return dict(u=u,R=R,C=C,R_L=R-L,C_R=C-R,delta=delta,radius=radius,
                blocked=min(u)>=0 and delta>=0,strong=min(u)>0 and C>R>L)


def candidates(v):
    # One-sided small dilations, then round. Every trial is checked again exactly.
    for k in range(1,21):
        yield k,[Q(round(D*x*(1+Q(1,2**k))),D) for x in v]


def by_case():
    with (OLD/"guard.csv").open(encoding="ascii",newline="") as f:
        guard=[r for r in csv.DictReader(f) if r["why"]=="gap"]
    with (PUB/"tables/scenes_01.csv").open(encoding="utf-8-sig",newline="") as f:
        scenes=[r for r in csv.DictReader(f) if r["method"]=="strict" and r["why"]=="gap"
                and r["action"]=="0" and r["family"]!="smooth" and r["regime"] in ("middle","stress")]
    geom=[json.loads(s) for s in (HERE/"geometry.jsonl").read_text("ascii").splitlines()]
    for a in (guard,scenes,geom):
        assert len(a)==len({r["case"] for r in a})==COUNT
    g,s,m=({r["case"]:r for r in a} for a in (guard,scenes,geom))
    assert g.keys()==s.keys()==m.keys()
    hashes=json.loads((PUB/"input.json").read_bytes())["files"]
    for key in sorted(m):
        row=m[key]
        assert row["input_sha"]==hashes[key]
        assert row["group"]==int(s[key]["group"])
        assert all(g[key][k]==s[key][k]==row[k] for k in ("family","regime"))
        yield row,g[key]


def verify(item,guard):
    key=item["case"]
    den=item["gram"]["denominator"]
    assert type(den) is int and den>0
    assert all(type(n) is int for r in item["gram"]["entries"] for n in r)
    G=[[Q(n,den) for n in r] for r in item["gram"]["entries"]]
    code=[[binary(n) for n in r] for r in item["code_gram"]]
    positive(G)
    positive(code)
    a=json.loads(guard["slopes"],parse_float=binary)[2]
    ad=json.loads(guard["slopes"],parse_float=Q)[2]
    L=max(Q(0),binary(guard["energy"]))
    Ld=max(Q(0),Q(guard["energy"]))
    assert a==list(map(binary,item["ell_run"]))
    assert binary(guard["energy"])==binary(item["energy_run"])
    assert binary(guard["gap"])==binary(item["max_gap_run"])<0
    err=max([abs(x-y) for r,t in zip(G,code) for x,y in zip(r,t)]
            +[abs(x-y) for x,y in zip(a,ad)]+[abs(L-Ld)])
    result=dict(case=key,group=item["group"],regime=item["regime"],waves=len(item["waves"]),
                state="unresolved",legacy="missing")
    old=item["legacy"]
    if old is None:
        return result
    v=list(map(binary,[old[0],*old[1]]))
    source=test(G,a,L,v)
    # The search reported min_i(u_i-ell_i), R-L, and R-C in float.
    old_diff=max(abs(x-binary(y)) for x,y in zip(
        (min(source["u"]),source["R_L"],-source["C_R"]),old[2:],strict=True))
    assert old_diff<Q(1,10**12)
    result["legacy"]="strict" if source["strong"] else "weak" if source["blocked"] else "failed"
    result["legacy_drift"]=float(old_diff)
    result["legacy_min_u_floor"]=min(source["u"])*U//1
    result["legacy_R_L_floor"]=source["R_L"]*U//1
    result["legacy_C_R_floor"]=source["C_R"]*U//1
    result["legacy_radius_floor"]=source["radius"]*U//1
    result["input_diff_ceil"]=-((-err*U)//1)
    if source["strong"] and err<source["radius"]:
        for matrix in (G,code):
            for ell,en in ((a,L),(ad,Ld)):
                assert test(matrix,ell,en,v)["strong"]
        result["state"]="blocked"
    # Choose the widest of 20 certified dyadic trials. Never infer feasibility by search failure.
    trial=max(((test(G,a,L,w)["radius"],k,w) for k,w in candidates(v)),key=lambda t:t[0])
    radius,k,w=trial
    if radius<=err:
        return result
    t=test(G,a,L,w)
    for matrix in (G,code):
        for ell,en in ((a,L),(ad,Ld)):
            assert test(matrix,ell,en,w)["strong"]
    result.update(state="blocked",dilation_k=k,den=D,
                  numerators=json.dumps([int(x*D) for x in w],separators=(",",":")))
    for j,x in enumerate(t["u"]):
        result[f"u{j}_floor"]=x*U//1
    for name in ("R","C","R_L","C_R","delta","radius"):
        result[name+"_floor"]=t[name]*U//1
    return result


def report():
    rows=[verify(*pair) for pair in by_case()]
    print("blocked, unresolved, failed legacy, dyadic",
          sum(x["state"]=="blocked" for x in rows),sum(x["state"]=="unresolved" for x in rows),
          sum(x["legacy"]!="strict" for x in rows),sum("den" in x for x in rows))
    for k in ("legacy_min_u_floor","legacy_R_L_floor","legacy_C_R_floor","legacy_radius_floor",
              "input_diff_ceil","legacy_drift","R_L_floor","C_R_floor","delta_floor","radius_floor"):
        f=max if k in ("input_diff_ceil","legacy_drift") else min
        vals=[(x[k],x["case"]) for x in rows if k in x]
        if vals:
            value,case=f(vals)
            print(k,case,value if k=="legacy_drift" else value/U)
    out=io.StringIO()
    fields=list(dict.fromkeys(k for x in rows for k in x))
    writer=csv.DictWriter(out,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--create"],["--check"]):
        raise SystemExit("proof.py --create|--check")
    path=HERE/"witness.csv"
    raw=report()
    if sys.argv[1]=="--create":
        with path.open("x",encoding="ascii",newline="") as f:
            f.write(raw)
    else:
        assert raw==path.read_text("ascii")
        print("all fields reproduced")
