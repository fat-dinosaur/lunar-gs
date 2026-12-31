"""Cross-check the two sealed summaries, the earlier controls and conservation identities."""
from pathlib import Path
import json
import csv
import hashlib
import sys

D=Path(__file__).resolve().parent
def need(ok,key):
    if not ok:
        raise ValueError(key)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def compare():
    evidence=read(D/"decision.json")
    need(all(sha(D/k)==h for k,h in evidence["outputs"].items()),"changed main")
    need(sha(D/"peer.json")=="6942b17ccf5ca51f623eac26118316748511aae582b250c703abcb4c162995d2","other lock")
    data=read(D/"peer.json")["results"]
    index={(v["gate"],v["kind"],v["role"],v["region"]):v for name in ("points","edges")
           for v in rows(D/(name+".csv"))}
    pairs={(v["gate"],v["kind"],v["before"],v["after"],v["region"]):v for v in rows(D/"pairs.csv")}
    need(len(index)==312 and len(pairs)==378,"row domain")
    result=dict(peer_discrete=0,peer_float=0,prior=0,gap=0.,differences=[])
    def check(k,x,y,old=False,metric=False):
        category="prior" if old else "peer_float" if metric else "peer_discrete"
        result[category]+=1
        if metric:
            gap=abs(float(x)-float(y))
            ok=gap<=1.e-8
            result["gap"]=max(result["gap"],gap)
        else:
            ok=float(x)==float(y)
        if not ok:
            result["differences"].append([k,x,y])
    for code,gate in (("primary","half"),("secondary","native")):
        v=data[code]
        for field,kind in (("points","point"),("horizontal4","x4")):
            for name,domain in v[field].items():
                for group,row in domain.items():
                    k="/".join((gate,kind,name,group))
                    ref=index[gate,kind,name,group]
                    for a,b in (("domain","total"),("R","ref"),("hit","pass10"),("answer","both"),
                                ("miss","lost"),("raw_answer","predicted"),("mae_mm","raw"),("cap100_mm","cap100")):
                        check(k+a,row[a],ref[b],metric=a.endswith("mm"))
                    check(k+"off",row["near"]+row["far"],int(ref["fail"])-int(ref["lost"]))
                    if kind=="x4":
                        check(k+"strong",row["strong"],ref["strong"])
                        check(k+"lost_strong",row["strong_miss"],ref["lost_strong"])
                        check(k+"reverse",row["opposite_or_flat"],int(ref["reversed"])+int(ref["erased"]))
        for name,y in v["original_to_arm_O"].items():
            r=index[gate,"point",name,"O"]
            for x,k in (("gain","old_fixed"),("loss","old_lost")):
                check(name+x,y[x],r[k])
            check(name+"before",sum(y["table"][0]),r["old_ok"])
        for name,row in v["opponent_to_dual"].items():
            g=evidence[gate]["opponents"][name]
            for k,q in (("H","H"),("O","O"),("pass_cap100_mm","with_cap"),("pass_mae_mm","with_raw")):
                check(name+k,row["delta"][k],g[q])
            for group in ("H","O","all"):
                t=pairs[gate,"point",name,"dual",group]
                w=row[group]
                for k,q in (("gain","gain"),("loss","lose"),("common","common")):
                    check(name+k,w[k],t[q])
                for i,k in enumerate(("before_mae","after_mae")):
                    check(name+k,w["common_mae_mm"][i],t[k],metric=True)
                for a,b,k in ((1,0,"prior_near"),(2,0,"prior_far"),(0,1,"to_near"),(0,2,"to_far"),
                              (1,2,"near_to_far"),(2,1,"far_to_near")):
                    check(name+k,w["table"][a][b],t[k])
    for (gate,kind,b,c,region),r in pairs.items():
        start=index[gate,kind,b,region]
        end=index[gate,kind,c,region]
        need(int(r["net"])==int(end["pass10"])-int(start["pass10"])==int(r["gain"])-int(r["lose"])
             and int(r["common"])+int(r["add"])==int(end["both"])
             and int(r["common"])+int(r["drop"])==int(start["both"]),"balance")
    prior=rows(D.parent/"R402/tables/points.csv")
    for row in prior:
        for a in ("free","no_anchor"):
            if row["group"] not in ("H","O","all"):
                continue
            for name,gate,key in ((a,"half",a+"_direct"),(a+".main","half",a),
                                  (a+".main_loose","native",a)):
                if row["method"]!=name:
                    continue
                current=index[gate,"point",key,row["group"]]
                for x,y in (("ok10","pass10"),("N","total"),("ref","ref"),("both","both"),
                            ("old_loss","old_lost"),("mae_mm","raw"),("cap100","cap100")):
                    check(name+x,row[x],current[y],old=True,metric=x in ("mae_mm","cap100"))
    need(result["prior"]==126,"prior comparisons")
    return result


if __name__=="__main__":
    out=compare()
    if sys.argv[1:]==["--save"]:
        with (D/"cross.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
            f.write("\n")
    else:
        need(not sys.argv[1:] and read(D/"cross.json")==out,"unchanged cross-check")
    print(out["peer_discrete"],out["peer_float"],out["prior"],out["gap"],len(out["differences"]))
    need(not out["differences"],"differences recorded")
