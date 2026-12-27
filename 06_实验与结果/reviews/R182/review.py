"""R182: public E036 panels only. No author code imports."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import csv
import hashlib
import io
from itertools import product, combinations
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parents[1] / "replication/E036/panels"
AXES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
ANCHORS = [(x, y) for axis in AXES for y in axis for x in axis]
WIDTHS = (128, 64)
MAPS = ("I", "R90", "R180", "R270", "M", "R90M", "R180M", "R270M")
FAMILIES = ("F", "T", "G", "P")
PAIRS = ("TF", "GT", "PT", "GP")
STEPS = (0, -2, 2, -4, 4)
K = range(-7, 8)
TAGS = ("joint", "s7", "s6")
PARAMS = [(a,b,d,f) for a,b,d in product(STEPS, repeat=3) for f in (("G","P") if d else ("T",))]
MODELS = {m: [i for i, (_,_,_,f) in enumerate(PARAMS)
              if (i == 0 if m=="F" else f in ("T",m))] for m in FAMILIES}


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def mean(xs):
    return math.fsum(xs)/len(xs) if xs else None


def med(xs):
    return median(xs) if xs else None


def shape_table():
    # High-precision coefficients and nearest-even integer ticks (one unit = 1/8 m).
    with localcontext() as ctx:
        ctx.prec = 60
        corners = []
        for i,j in ANCHORS:
            x,y = Decimal(i)/64, Decimal(j)/64
            s = x*x+y*y
            corners.append((x,y,dict(T=Decimal(0), G=(-2*s).exp(), P=max(1-s,Decimal(0))**2)))
        return [tuple(int((8*(a*x+b*y+d*basis[f])).to_integral_value(rounding=ROUND_HALF_EVEN))
                      for x,y,basis in corners) for a,b,d,f in PARAMS]


Q = shape_table()


def surface(i, h):
    z = int(8*h)
    return tuple(z + v for v in Q[i])


def distance(i,h,j,t):
    d = [a-b for a,b in zip(surface(i,h),surface(j,t),strict=True)]
    s, n = sum(d), len(d)
    sq = sum(x*x for x in d)
    return dict(rms_m=math.sqrt(sq/n)/8, sup_m=max(map(abs,d))/8,
                centered_rms_m=math.sqrt(n*sq-s*s)/(8*n),
                centered_sup_m=max(abs(n*x-s) for x in d)/(8*n),
                shift_free_m=(max(d)-min(d))/16)


def load():
    expected = {(w,k): SRC / f"k{k+7:02d}_w{w:03d}.json" for w,k in product(WIDTHS,K)}
    check(set(expected.values()) == set(SRC.glob("*.json")), "panel identities")
    data = {}
    for key, path in expected.items():
        p = json.loads(path.read_bytes())
        check((p["width"],p["k"]) == key, key)
        data[key] = p
    return data


def validate(p):
    n = p["n"]
    l,r = p["range_m"]
    check((r-l)*2 == n-1 and l*2 == int(l*2) and r*2 == int(r*2), "common labels")
    check(0 <= p["nfine"]-(4*(n-1)+193) <= 6, "lattice clearance")
    check(p["tau"] in range(-48,49) and len(p["cameras"]) == 2, "geometry")
    direct = p["direct"]
    check(all(0 <= z < 1e-9 for z in direct["max_signal_error"]+[direct["max_score_error"]]), "reprojection")
    for c in p["cameras"]:
        check(c["overlap"] == 0 and 0<=c["lines"][0]<=c["lines"][1] and
              all(v>0 for v in c["sizes"]), "camera summary")
    profiles = p["profiles"]
    check(len(profiles)==len({q["signature"] for q in profiles})==225, "profile identities")
    for z in [p["old"]]+[q["signature"] for q in profiles]:
        check(len(bytes.fromhex(z))==32,"signature")
    for q in profiles:
        x,y,j = q["counts"]
        check(all(type(c) is int for c in q["counts"]) and
              max(0,x+y-n)<=j<=min(x,y)<=max(x,y)<=n,"eligibility")
        check(len(q["peak"])==8, "D4")
        for joint,u,v in q["peak"]:
            for a,b,num in ((joint,None,j),(u,v,x),(v,u,y)):
                check(bool(a)==bool(num),"presence")
                if not a:
                    continue
                h, mult, s = a[:3]
                check(l<=h<=r and int(h*2)==h*2 and type(mult) is int and
                      1<=mult<=num and -1<=s<=1,"peak")
                if b is None:
                    check(len(a)==3,"joint")
                else:
                    check(len(a)==4 and (not joint or joint[2]<=s+1e-12),"order")
                    if a[3] is not None:
                        check(joint and b and -1<=a[3]<=1 and a[3]<=b[2]+1e-12
                              and min(s,a[3])<=joint[2]+1e-12,"transfer")
                    if b and h==b[0]:
                        check(a[3]==b[2],"same label")


def top(profiles, ids, m, tag):
    # Eligibility and maximization see only this phase's own score.
    cand = [(i,profiles[i]["peak"][m][tag]) for i in ids if profiles[i]["peak"][m][tag]]
    check(cand,"no winner in this release")
    i,z = max(cand,key=lambda item:item[1][2])
    return i,z,sum(r[1] for _,r in cand if r[2]==z[2])


def layout_groups(name):
    # j = 5 * position(a) + position(b); v = position(d) in 1..4; f=0,1.
    cases = {
        "T_then_G_then_P": lambda j,v,f: j if not v else 25+100*f+4*j+v-1,
        "G_then_P": lambda j,v,f: 5*j+v if not f or not v else 125+4*j+v-1,
        "abfd": lambda j,v,f: j*9+(v+4*f if v else 0),
        "abdf": lambda j,v,f: j*9+(2*v+f-1 if v else 0),
        "T_then_abdf": lambda j,v,f: j if not v else 25+8*j+2*v+f-2,
        "T_then_abfd": lambda j,v,f: j if not v else 25+8*j+4*f+v-1,
        "dfab": lambda j,v,f: j if not v else 25+(2*v+f-2)*25+j,
    }
    ix = cases[name]
    return dict(F=[0], T=[ix(j,0,0) for j in range(25)],
                **{tag:[ix(j,v,f) for j,v in product(range(25),range(5))]
                   for f,tag in enumerate("GP")})


def layout_check(panels):
    check(MODELS == layout_groups("abdf"),"index dictionary")
    result = {}
    for name in ("T_then_G_then_P","G_then_P","abfd","abdf","T_then_abdf","T_then_abfd","dfab"):
        ids = layout_groups(name)
        found = 0
        for panel in panels.values():
            selected = set()
            for indexes,m,tag in product(ids.values(),range(8),range(3)):
                i, z, _ = top(panel["profiles"],indexes,m,tag)
                selected.add((i,z[0]))
            found += len(selected)==panel["direct"]["n"]
        result[name] = found
    check(result["abdf"] == 30,"direct.n")
    return result


def readout(p,m,fam):
    rr = p["profiles"]
    idx = MODELS[fam]
    sel = [top(rr,idx,m,j) for j in range(3)]
    row = dict(width=p["width"],k=p["k"],tau=p["tau"],code=MAPS[m],family=fam)
    for tag,(i,z,ties) in zip(TAGS,sel,strict=True):
        a,b,d,_ = PARAMS[i]
        h = z[0]
        values = dict(i=i,h=h,a=a,b=b,d=d,score=z[2],ties=ties,radial_edge=int(h in p["range_m"]),
                      a_edge=int(abs(a)==4),b_edge=int(abs(b)==4),d_edge=int(abs(d)==4),
                      edge=int(max(abs(a),abs(b),abs(d))==4))
        if tag != "joint":
            values.update(test=z[3],drop=None if z[3] is None else z[2]-z[3])
        row.update({tag+"_"+k:v for k,v in values.items()})
    _, (i,x,_), (j,y,_) = sel
    row.update(distance(i,x[0],j,y[0]))
    good = x[3] is not None and y[3] is not None
    hit = good and min(x[2],x[3],y[2],y[3]) >= .96
    row.update(valid=int(good),value=min(x[3],y[3]) if good else -1.,
               joint_high=int(row["joint_score"]>=.96),four_high=int(hit),
               witness=int(hit and row["sup_m"]<=4),same_parameters=int(i==j),
               same_surface=int(row["sup_m"]==0),label_gap_m=abs(x[0]-y[0]))
    check(row["four_high"]<=row["joint_high"],"inconsistent joint peak")
    return row


def diff_counts(x):
    return dict(n=len(x),mean=mean(x),median=med(x),up=sum(v>0 for v in x),
                tie=x.count(0),down=sum(v<0 for v in x))


def pair_table(wins):
    records, scores = [], []
    index = {(r["width"],r["k"],r["code"],r["family"]):r for r in wins}
    for w,comparison in product(WIDTHS,PAIRS):
        f,g = comparison
        table = {}
        for k,m in product(K,MAPS):
            x,y = index[w,k,m,f], index[w,k,m,g]
            delta = x["value"]-y["value"]
            r = dict(width=w,pair=comparison,k=k,code=m,left=x["value"],right=y["value"],
                     delta=delta,common=int(x["valid"] and y["valid"]),
                     valid_left=x["valid"],valid_right=y["valid"])
            for tag in ("s7","s6"):
                a,b = x[tag+"_test"],y[tag+"_test"]
                r[tag+"_difference"] = (a if a is not None else -1)-(b if b is not None else -1)
                r[tag+"_common"] = int(a is not None and b is not None)
                r[tag+"_same"] = int(all(x[tag+"_"+key]==y[tag+"_"+key] for key in ("i","h")))
            table[k,m] = r
        for k in K:
            wrong = [table[k,m] for m in MAPS[1:]]
            for m in MAPS:
                r = table[k,m]
                r["common8"] = int(all(table[k,c]["common"] for c in MAPS))
                for metric in ("delta","left"):
                    largest = max(wrong,key=lambda e:e[metric])
                    r["wrong_"+metric] = largest[metric]
                    r["wrong_"+metric+"_code"] = largest["code"]
                records.append(r)
        for m in MAPS:
            z = [table[k,m] for k in K]
            r = dict(width=w,pair=comparison,code=m,**diff_counts([x["delta"] for x in z]))
            for mask in ("common","common8"):
                r.update({mask+"_"+k:v for k,v in diff_counts([x["delta"] for x in z if x[mask]]).items()})
            for tag in ("s7","s6"):
                r[tag+"_gain"] = mean([x[tag+"_difference"] for x in z])
                valid = [x[tag+"_difference"] for x in z if x[tag+"_common"]]
                r[tag+"_common_n"] = len(valid)
                r[tag+"_common_gain"] = mean(valid)
                r[tag+"_same"] = sum(x[tag+"_same"] for x in z)
            scores.append(r)
    tests = {}
    for w,comparison in product(WIDTHS,PAIRS):
        z = [x for x in scores if x["width"]==w and x["pair"]==comparison]
        orig = z[0]
        wrong = max(z[1:],key=lambda r:r["mean"])
        rows = [table for table in records if table["width"]==w and
                table["pair"]==comparison and table["code"]=="I"]
        tests[f"{w}_{comparison}"] = dict(
            full=orig["mean"], common_n=orig["common_n"], common=orig["common_mean"],
            fixed_code=wrong["code"], fixed=wrong["mean"], wins=orig["up"],
            window_best_gain=mean([r["wrong_delta"] for r in rows]),
            wins_over_best_gain=sum(r["delta"]>r["wrong_delta"] for r in rows),
            met=bool(orig["mean"]>0 and orig["common_n"] and orig["common_mean"]>0
                     and orig["up"]>=9 and orig["mean"]>wrong["mean"]))
    return records,scores,tests


def directions(wins):
    out = []
    for w,m,f in product(WIDTHS,MAPS,FAMILIES):
        z = [x for x in wins if (x["width"],x["code"],x["family"])==(w,m,f)]
        good = [x["value"] for x in z if x["valid"]]
        r = dict(width=w,code=m,family=f,all_n=len(z),value=mean([x["value"] for x in z]),
                 valid_n=len(good),valid_value=mean(good))
        for tag in TAGS:
            t = tag+"_"
            r[t+"score"] = mean([x[t+"score"] for x in z])
            for key in ("a_edge","b_edge","d_edge","edge","radial_edge"):
                r[t+key] = sum(x[t+key] for x in z)
            r[t+"zero_d"] = sum(x[t+"d"]==0 for x in z)
            if tag != "joint":
                tests = [x[t+"test"] for x in z]
                idx = [x for x in z if x[t+"test"] is not None]
                r[t+"valid_n"] = len(idx)
                r[t+"test"] = mean([v if v is not None else -1 for v in tests])
                r[t+"drop"] = r[t+"score"]-r[t+"test"]
                for key in ("score","test","drop"):
                    r[t+"valid_"+key] = mean([x[t+key] for x in idx])
        for key in ("same_parameters","same_surface","joint_high","four_high","witness"):
            r[key] = sum(x[key] for x in z)
        r["labels_near"] = sum(x["label_gap_m"]<=4 for x in z)
        r["surfaces_near"] = sum(x["sup_m"]<=4 for x in z)
        r["labels_only"] = r["labels_near"]-r["surfaces_near"]
        for key in ("label_gap_m","sup_m","rms_m","centered_sup_m","centered_rms_m","shift_free_m"):
            values = [x[key] for x in z]
            r[key+"_mean"], r[key+"_median"], r[key+"_max"] = mean(values),med(values),max(values)
        out.append(r)
    return out


def window_table(data):
    out = []
    for (w,k),p in data.items():
        r = dict(width=w,k=k,tau=p["tau"],n=p["n"],nfine=p["nfine"],
                 lo=p["range_m"][0],hi=p["range_m"][1],unique_keys=p["direct"]["n"])
        for i,c in enumerate(p["cameras"]):
            l,h = c["lines"]
            # Only selected envelopes at the other panels' own offsets, inclusive lines.
            spans = [data[w,j]["cameras"][i]["lines"] for j in K if abs(j-k)>1]
            gap = min(max(left-h,l-right)-1 for left,right in spans)
            check(gap>0 and p["unqueried_rows"][i]>0,"line gap")
            r.update({f"cam{i}_"+key:v for key,v in dict(lo=l,hi=h,mask7=c["sizes"][0],
                      mask6=c["sizes"][1],shared=c["overlap"],panel_gap=gap,
                      reported_gap=p["unqueried_rows"][i]).items()})
        for f,ids in dict(**MODELS,U=range(225)).items():
            r[f+"_n"] = len(ids)*p["n"]
            for j,tag in enumerate(("q7","q6","both")):
                r[f+"_"+tag] = sum(p["profiles"][i]["counts"][j] for i in ids)
        for suffix in ("_n","_q7","_q6","_both"):
            check(r["U"+suffix]==r["G"+suffix]+r["P"+suffix]-r["T"+suffix],"shared counts")
        out.append(r)
    return out


def source_hash():
    return {path.name:hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for path in sorted(SRC.glob("*.json"))}


def audit(data):
    for p in data.values():
        validate(p)
    check(len(set(Q))==225 and all(max(map(abs,z))<=96 for z in Q),"quantization")
    check(len({tuple(x-z[0] for x in z) for z in Q})==225,"constant duplicates")
    windows = window_table(data)
    wins = [readout(p,m,f) for p in data.values() for m,f in product(range(8),FAMILIES)]
    groups = directions(wins)
    pairs,scores,tests = pair_table(wins)
    diag = dict(sources_sha256_lf=source_hash(),layout_matches=layout_check(data),
                conditional_order="a,b,d,(G,P); I first",tests=tests,
                selected_slots=len(wins)*3,selected_keys=sum(x["unique_keys"] for x in windows),
                selected_ties=sum(x[t+"_ties"]>1 for x in wins for t in TAGS),
                raw_ties=sum(v[1]>1 for p in data.values() for q in p["profiles"]
                             for peaks in q["peak"] for v in peaks),
                reported_max_error=max(max(z["direct"]["max_signal_error"]+
                                           [z["direct"]["max_score_error"]]) for z in data.values()),
                witness_rows=[(x["width"],x["k"],x["code"],x["family"],x["s7_i"],
                               x["s7_h"],x["s6_i"],x["s6_h"]) for x in wins if x["witness"]])
    lookup = {(x["width"],x["k"],x["code"],x["family"]):x for x in wins}
    for w,k,m,tag in product(WIDTHS,K,MAPS,TAGS):
        f,t,g,p = [lookup[w,k,m,f] for f in FAMILIES]
        for x,y in ((t,f),(g,t),(p,t)):
            check(x[tag+"_score"]>=y[tag+"_score"],"nested training")
            if x[tag+"_i"] in MODELS[y["family"]]:
                check(all(x.get(tag+"_"+key)==y.get(tag+"_"+key)
                          for key in ("i","h","score","test")),"nested selection")
    for w in WIDTHS:
        rows = [r for r in windows if r["width"]==w]
        perc = {}
        for f in ("F","T","G","P","U"):
            sums = {a:sum(x[f+"_"+a] for x in rows) for a in ("n","q7","q6","both")}
            perc[f] = sums
        mx = {f:max((x for x in groups if x["width"]==w and x["family"]==f and x["code"]!="I"),
                    key=lambda x:x["value"]) for f in FAMILIES}
        by_family = {}
        for f in FAMILIES:
            physical = [lookup[w,k,"I",f] for k in K]
            wrong = [[lookup[w,k,m,f] for m in MAPS[1:]] for k in K]
            best = [max(x["value"] for x in row) for row in wrong]
            for x,b in zip(physical,best,strict=True):
                x["best_wrong"] = b
                x["beat_wrong"] = int(x["value"]>b)
            by_family[f] = dict(fixed_code=mx[f]["code"],fixed=mx[f]["value"],best_mean=mean(best),
                                wins=sum(x["beat_wrong"] for x in physical),
                                available=sum(x["valid"] for x in wins if x["width"]==w and x["family"]==f),
                                wrong_witnesses=sum(x["witness"] for row in wrong for x in row))
        for x in wins:
            if x["width"]==w and x["code"]!="I":
                x.update(best_wrong=None,beat_wrong=None)
        passed = {c:tests[f"{w}_{c}"]["met"] for c in PAIRS}
        diag[str(w)] = dict(candidates=perc,absolute_controls=by_family,
                            total_n=sum(x["n"] for x in rows),total_fine=sum(x["nfine"] for x in rows),
                            zero_relief_match=True,development_only=(w==64),
                            stepwise=dict(TF=passed["TF"],GT=passed["TF"] and passed["GT"],
                                          PT=passed["TF"] and passed["PT"],
                                          GP=passed["TF"] and passed["GT"] and passed["GP"]))
    return {"windows.csv":windows,"wins.csv":wins,"pairs.csv":pairs,
            "directions.csv":groups,"scores.csv":scores,"audit.json":diag}


def format_table(name,obj):
    if name.endswith(".json"):
        return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n"
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(obj[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(obj)
    return buf.getvalue()


def emit(outputs):
    check(sys.argv[1:] in ([],["--create"]),"use no arguments for comparison or --create in fresh directory")
    create = len(sys.argv)>1
    if create:
        check(not any((ROOT/name).exists() for name in outputs),"refuse overwrite")
    for name,obj in outputs.items():
        path = ROOT/name
        target = format_table(name,obj)
        if create:
            with path.open("x",encoding="utf-8",newline="") as file:
                file.write(target)
        else:
            check(path.read_text(encoding="utf-8")==target,"mismatch "+name)
        print(name,len(obj),hashlib.sha256(target.encode()).hexdigest()[:16])


if __name__=="__main__":
    emit(audit(load()))
