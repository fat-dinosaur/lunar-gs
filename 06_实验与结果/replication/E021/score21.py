"""E021. Score only owner-verified rows, using exact arithmetic on all vote boundaries."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import fsum, isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custody21 import HOME, verified_rows
from common21 import METHODS, intervals, encode, sha, put, require
from psf_pairs import LEVELS, SHIFTS, EPSILONS

ARMS = ("control", "corner", "random")
VOTES = ("H1", "H2", "H3")
EXPECTED = ("a_inflated", "a_pair", "a_shared", "b_inflated", "b_main", "joint")
require(tuple(METHODS)==EXPECTED, "interval order")


def csv(rows):
    keys = list(rows[0])
    lines = [",".join(keys)]
    for r in rows:
        parts = [str(x) for x in r.values()]
        require(list(r)==keys and not any(set(x) & set('\n\r,"') for x in parts),"plain CSV")
        lines.append(",".join(parts))
    return ("\n".join(lines)+"\n").encode("ascii")


def proposal(y, z):
    # Both averages cancel after scaling the covariance by sample count.
    y, z = [list(map(lambda u:F(float(u)),a)) for a in (y,z)]
    n = len(y)-2
    dx = [(y[j+1]-y[j-1])/2 for j in range(1,n+1)]
    dz = [z[j]-y[j] for j in range(1,n+1)]
    den = n*sum(x*x for x in dx)-sum(dx)**2
    require(den>=0,"negative variance")
    if den==0:
        return 0.
    num = n*sum(x*u for x,u in zip(dx,dz,strict=True))-sum(dx)*sum(dz)
    return float(min(F(1,2),max(-F(1,2),num/den)))


def direction(h):
    return int(h[0]>0)-int(h[1]<0)


def assess(key, record, t):
    arm, base, k, m = (t[j] for j in ("arm","base_case","case","m"))
    d, e, g, b = (t[j] for j in ("d","eps","g","b"))
    require(arm in range(3) and base in range(72) and k==3*base+arm and
            m in (4,8) and t["level"]==LEVELS[base//12] and
            d==SHIFTS[base//2%6] and e==EPSILONS[base%2],"condition identity")
    require(.75<=g<=1.25 and abs(b)<=.125 and
            (arm!=0 or (g,b)==(1.,0.)) and
            (arm!=1 or (g,b) in ((.75,-.125),(1.25,.125))),"calibration")
    ix = slice(8-m,9+m)
    y, z = t["y"][ix], t["z"][ix]
    v = record["v"]["dual"]
    h = intervals(record)
    require(list(h)==list(METHODS) and v["mode"]=="affine" and
            v["status"] in ("unknown","bounded"),"affine evidence")
    l, r = v["gain"]
    require(.75<=l<=g<=r<=1.25,"incorrect gain")
    a, q = h["a_shared"], h["b_main"]
    lo, hi = h["joint"]
    require(lo==max(a[0],q[0]) and hi==min(a[1],q[1]),"intersection")
    for broad, narrow in (("a_inflated","a_shared"),("b_inflated","b_main")):
        require(h[broad][0]<=h[narrow][0] and h[narrow][1]<=h[broad][1],"expansion")
    row = dict(id=key, group=t["group"], case=k, base=base, arm=arm, level=t["level"],
               m=m, eps=e, d=d, gain=g, bias=b, overscale=int(any(x>1 or x<0 for x in z)),
               gain_l=l, gain_h=r, columns=len(v["cuts"]),
               certificate=sha(encode(v)), input=record["input_sha256"])
    for name, (l,r) in h.items():
        require(-.5<=l<=d<=r<=.5 and
                (t["level"]!="flat" or (l,r)==(-.5,.5)),"unsafe interval "+name)
        step = max(l,min(0.,r))
        require(min(0,d)<=step<=max(0,d),"endpoint")
        row[name+"_l"], row[name+"_h"] = l,r
        row[name+"_dir"] = direction((l,r))
        row[name+"_step"] = step
    step = row["joint_step"]
    raw = proposal(y,z)
    row["raw"] = raw
    require(isfinite(raw),"estimator")
    for i in (1,2):
        value = max(min(0.,i*step),min(max(0.,i*step),raw))
        require(abs(F(value)-F(d))<=abs(F(d)) and
                (i>1 or min(0,d)<=value<=max(0,d)),"unsafe move")
        row["safe"+str(i)] = value
    return row


def primary(r):
    return r["m"]==8 and r["eps"]==2**-10 and r["level"] in LEVELS[:4]


def width(r,m):
    return F(r[m+"_h"])-F(r[m+"_l"])


def vote(rows):
    require(len(rows)==24 and len({r["base"] for r in rows})==24,"primary strata")
    n = 24
    dirs = {m:sum(r[m+"_dir"]!=0 for r in rows) for m in METHODS}
    widths = {m:sum(width(r,m) for r in rows)/n for m in METHODS}
    mae = sum(abs(F(r["d"])-F(r["joint_step"])) for r in rows)/n
    zero = sum(abs(F(r["d"])) for r in rows)/n
    require(zero==F(11,64),"primary baseline")
    a = widths["a_pair"]-widths["a_shared"]
    b = min(widths["a_shared"],widths["b_main"])-widths["joint"]
    return dict(directions=dirs["joint"], mean_width=float(widths["joint"]),
                near_mae=float(mae), shared_gain=float(a), intersection_gain=float(b),
                dir_net_shared=dirs["a_shared"]-dirs["a_pair"],
                H1=int(dirs["joint"]>=18 and widths["joint"]<=F(1,8) and 2*mae<zero),
                H2=int(a>=F(1,200) and dirs["a_shared"]>=dirs["a_pair"]),
                H3=int(b>=F(1,1000)))


def group_result(g,rows):
    require(len(rows)==432 and {(r["case"],r["m"]) for r in rows}==
            {(k,m) for k in range(216) for m in (4,8)},"paired population")
    out = dict(group=g)
    for i, name in enumerate(ARMS):
        arm = [r for r in rows if r["arm"]==i]
        require(len({(r["gain"],r["bias"]) for r in arm})==1,"gain group")
        cell = vote([r for r in arm if primary(r)])
        out.update({name+"_"+k:x for k,x in cell.items()})
    out.update({k:int(all(out[a+"_"+k] for a in ARMS[1:])) for k in VOTES})
    return out

def summarize(rows):
    n = len(rows)
    def mean(values):
        return fsum(values)/n
    by_method = {}
    for m in METHODS:
        by_method[m] = dict(
            directions=sum(r[m+"_dir"]!=0 for r in rows),
            whole=sum((r[m+"_l"],r[m+"_h"])==(-.5,.5) for r in rows),
            width=mean(r[m+"_h"]-r[m+"_l"] for r in rows),
            endpoint_mae=mean(abs(r[m+"_step"]-r["d"]) for r in rows))
    moves = {}
    for j in ("raw","safe1","safe2"):
        moves[j] = dict(mae=mean(abs(r[j]-r["d"]) for r in rows),
                        wrong=sum(r[j]!=0 and (r[j]>0)!=(r["d"]>0) for r in rows),
                        still=sum(r[j]==0 for r in rows),
                        worse=sum(abs(F(r[j])-F(r["d"]))>abs(F(r["d"])) for r in rows))
    return dict(n=n,intervals=by_method, proposal=moves, zero_mae=mean(abs(r["d"]) for r in rows),
                gain_width=mean(r["gain_h"]-r["gain_l"] for r in rows),
                overscale=sum(r["overscale"] for r in rows),columns=sum(r["columns"] for r in rows),
                b_tightens=sum(r["joint_l"]>r["a_shared_l"] or
                               r["joint_h"]<r["a_shared_h"] for r in rows),
                b_adds=sum(r["joint_dir"]!=0 and r["a_shared_dir"]==0 for r in rows))


def summary(rows, groups, dev):
    n = len(groups)
    require(n in (1,2,3,4) if dev else n==32,"group count")
    require(len(rows)==432*n and len({r["id"] for r in rows})==len(rows),"anonymous ids")
    votes = {k:sum(g[k] for g in groups) for k in VOTES}
    strata = {"all":summarize(rows)}
    primary_votes, pairs = {},{}
    for arm,label in enumerate(ARMS):
        primary_votes[label] = {k:sum(g[label+"_"+k] for g in groups) for k in VOTES}
        part = [r for r in rows if r["arm"]==arm]
        cells = defaultdict(list)
        for r in part:
            spec = str(r["m"])+"-"+("10" if r["eps"]==2**-10 else "28")+"-"
            cells["all"].append(r)
            cells[spec+r["level"]].append(r)
            if r["level"] in LEVELS[:4]:
                cells[spec+"strong"].append(r)
            if primary(r):
                cells["primary"].append(r)
                cells["primary-"+{1/64:"1_64",1/8:"1_8",3/8:"3_8"}[abs(r["d"])]].append(r)
        strata[label] = {k:summarize(v) for k,v in cells.items()}
        current = {(r["group"],r["base"]):r for r in cells["primary"]}
        require(len(current)==24*n,"primary count")
        if arm==0:
            control = current
        else:
            require(current.keys()==control.keys(),"calibration pair")
            for m in METHODS:
                delta = Counter(int(current[k][m+"_dir"]!=0)-int(control[k][m+"_dir"]!=0)
                                for k in current)
                pairs[label+"_"+m] = dict(gained=delta[1],lost=delta[-1],same=delta[0],
                    mean_width_change=float(sum(width(v,m)-width(control[k],m)
                                                for k,v in current.items())/len(current)))
    return dict(id="E021",dev=dev,n=len(rows),groups=n,votes=votes,by_arm=primary_votes,
                passed=None if dev else {k:v>=24 for k,v in votes.items()},
                hard_gate=True, paired_vs_control=pairs, strata=strata)


def score(folder,input_pin,seal,dev):
    rows = []
    seen = {}
    for key,record,t in verified_rows(folder,input_pin,seal,dev):
        x=sha(encode(record))
        require(seen.setdefault(record["input_sha256"],x)==x,"identical observation changed")
        rows.append(assess(key,record,t))
        if len(rows)%1024==0:
            print("verified",len(rows),flush=True)
    rows.sort(key=lambda r:(r["group"],r["case"],r["m"]))
    n = len(rows)//432
    groups = [group_result(g,[r for r in rows if r["group"]==g]) for g in range(n)]
    stats = summary(rows,groups,dev)
    files = {"requests.csv":csv(rows),"groups.csv":csv(groups),"summary.json":encode(stats)}
    receipt = dict(input=input_pin,prediction=seal,files={k:sha(b) for k,b in files.items()})
    for k,b in files.items():
        put(folder/"score"/k,b)
    put(folder/"score/receipt.json",encode(receipt))
    print(encode(receipt).decode(),stats["votes"])
    return groups,stats


if __name__=="__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode",choices=("devA","devB","evaluation","replayA"))
    parser.add_argument("input")
    parser.add_argument("prediction")
    args = parser.parse_args()
    score(HOME/args.mode,args.input,args.prediction,args.mode.startswith("dev"))
