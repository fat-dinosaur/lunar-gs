"""Post hoc exact split of a paired MAE difference into spatial and across-site cancellation."""
import csv
from hashlib import sha256
import json
from math import fsum,isclose
from pathlib import Path
from argparse import ArgumentParser
from statistics import median

HERE=Path(__file__).resolve().parent
EX=HERE.parents[1]
AUDIT=EX/"reviews/R028"
FIRST=EX/"replication/E007_release"
PRED=EX/"replication/E007_predictions"
METHODS=["inverse","stereo","prior","joint","plane"]
DAYS=["20080312","20080326","20080629"]


def check(t,msg):
    if not t:
        raise ValueError(msg)


def get(p,pin=None):
    data=p.read_bytes()
    if pin:
        check(sha256(data).hexdigest()==pin,"digest "+p.name)
    return json.loads(data)


def rows(p):
    with p.open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def split():
    release=get(FIRST/"release.json","1061603a50f5eba73ce9b01663b6d867a0aab3d0fbeb8dda88d30f2d8caa8eba")
    y=get(FIRST/"observations.json",release["reference_sha256"])["records"]
    index=get(PRED/"prediction.json",release["predictions_sha256"])["records"]
    primary=get(FIRST/"first_summary.json",release["summary_sha256"])
    curve={(r["key"],r["other"]):r for r in rows(AUDIT/"contrasts.csv")}
    aggregate={(r["layer"],r["population"],r["other"]):r for r in rows(AUDIT/"summary.csv")}
    roster={r["key"]:r for r in rows(AUDIT/"sites.csv")}
    check(len(roster)==154 and len(curve)==135*5 and len(aggregate)==40,"R028 keys")
    values=[]
    for i,(entry,obs) in enumerate(zip(index,y,strict=True),1):
        k=f"{i:03}"
        addr=entry["binding"]["position"]
        check((obs["day"],obs["row"])==(addr["date"],int(addr["row"])) and not obs["issues"],"identity")
        f=get(PRED/(k+".json"),entry["receipt_sha256"])["result"]
        for m in METHODS:
            r=roster[k]
            group=f["estimands"].get("common",{})
            check(r["date"]==obs["day"] and int(r["row"])==obs["row"],"R028 labels")
            check(bool(int(r["nominal40"]))==bool(group.get("gs",{}).get("nominal40")) and
                  bool(int(r["guard40"]))==bool(group.get("gs",{}).get("guard40")),"R028 domain")
            if r["nominal40"]!="1":
                check((k,m) not in curve,"extra contrast")
                continue
            s=curve[k,m]
            check(all(r[z]==s[z] for z in ("row","date","nominal40","guard40")),"contrast address")
            r=s
            gs,b=group["gs"]["d40_m"],group[m]["d40_m"]
            diff,ref=gs-b,obs["height_m"]
            cap=abs(diff)
            A=float(r["mean_abs_m"])
            check(abs(diff-float(r["d40_m"]))<1e-10 and cap<A+1e-10,"P1 contrast")
            win=abs(b-ref)-abs(gs-ref)
            inside=min(b,gs)<ref<max(b,gs)
            check(abs(win)<cap+1e-10 and (inside or abs(abs(win)-cap)<1e-10),"absolute loss bound")
            check(abs(win-(min(cap,max(-cap,(2*ref-b-gs)*(1 if gs>=b else -1)))))<1.e-10,"clipped margin")
            values.append(dict(key=k,day=obs["day"],other=m,guard40=int(r["guard40"]),A_m=A,
                               C_m=cap,gain_m=win,partial=int(inside),grid_m=float(r["grid_mad_m"])))
    check(len(values)==675,"nominal domain")
    output=[]
    for layer in ("nominal40","guard40"):
        for m in METHODS:
            data=[r for r in values if r["other"]==m and (layer=="nominal40" or r["guard40"])]
            counts={d:sum(x["day"]==d for x in data) for d in DAYS}
            def avg(fn):
                return fsum(fn(v)/(3*counts[v["day"]]) for v in data)
            A,C,G=[avg(lambda r:r[col]) for col in ("A_m","C_m","gain_m")]
            T=avg(lambda r:abs(r["gain_m"]))
            q=aggregate[layer,"equal3",m]
            table=(primary if layer=="nominal40" else primary["protected"])["point"]["equal_pass_mae_m"]
            check(abs(G-(table[m]-table["gs"]))<1e-10 and abs(C-float(q["cap_m"]))<1e-10 and
                  abs(A-float(q["mean_abs_m"]))<1.e-10 and abs(G)<=T+1.e-10 and T<=C+1.e-10,"reduction")
            check(min(A,C,T)>0 and isclose(G,A*(C/A)*(T/C)*(G/T),abs_tol=1.e-12),"factorization")
            n=len(data)
            output.append(dict(layer=layer,other=m,n=n,A_m=A,C_m=C,T_m=T,gain_m=G,
                  within_loss_fraction=1-C/A,between_loss_fraction=1-abs(G)/T,
                  intermediate_loss_fraction=1-T/C,alignment=G/T,
                  gs_better=sum(x["gain_m"]>0 for x in data),gs_worse=sum(x["gain_m"]<0 for x in data),
                  partial=sum(x["partial"] for x in data),median_abs_change_m=median(x["C_m"] for x in data)))
    return values,output


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--archive",action="store_true")
    args=cli.parse_args()
    values,report=split()
    for name,table in [("by_site",values),("decomposition",report)]:
        if args.archive:
            with (HERE/(name+".csv")).open("x",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
                w.writeheader()
                w.writerows(table)
        archived=list(rows(HERE/(name+".csv")))
        for x,y in zip(archived,table,strict=True):
            check(x.keys()==y.keys(),"field")
            for k,v in y.items():
                check(isclose(float(x[k]),v,abs_tol=1e-11,rel_tol=1e-12) if type(v) is float
                      else x[k]==str(v),"value "+k)
        print(name,len(table),"verified")


if __name__=="__main__":
    main()
