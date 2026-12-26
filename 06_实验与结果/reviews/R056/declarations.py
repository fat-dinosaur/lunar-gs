"""Only the four published geometry / identity tables. No asset I/O."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from io import StringIO
import json
import re
import subprocess

from frozen import ROOT, TRACKS, VIEWS, compare, encode, require, sha, snapshot
from layout import table


BASE = "23da0e373be5fcf8b52e3291b0ec9b51c8a438ef"
ORBIT = "04_月球数据/eimmart_orbit/"
SCENES = "04_月球数据/eimmart_images/products.json"
WINDOW = ORBIT+"station_windows.csv"
INPUT = ORBIT+"inputs.csv"
SUMMARY = ORBIT+"station_summary.json"
LEVELS = list(range(-11000,11001,250))


def fixed(files):
    for name in (SCENES,WINDOW,INPUT,SUMMARY):
        raw = subprocess.check_output(["git","--no-replace-objects","--no-lazy-fetch",
                                       "cat-file","blob",BASE+":"+name],cwd=ROOT)
        require(raw==(ROOT/name).read_bytes()==files.setdefault(name,raw),"public declaration "+name)
    return {k:sha(files[k]) for k in (SCENES,WINDOW,INPUT,SUMMARY)}


def rows(raw):
    return list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))


def instruments(files):
    inputs = rows(files[INPUT])
    selected = {r["file"]:r for r in inputs if r["solution"] in ("both","grail","v02","v07")}
    require(len(inputs)==19 and len(selected)==16 and
            Counter(x["kind"] for x in selected.values())==
            dict(label=4,lsk=1,sclk=1,pck=2,fk=3,ik=1,spk=2,ck=2) and
            {"lro_sm_25_grgm900c_l600.bsp","e020_v02.bc","lrolc_2012213_2012245_v07.bc"}
            <=selected.keys(),"main kernel selection")
    # Labels only. In particular, do not resolve a path in the declared asset namespace.
    assets = {"local/eimmart_orbit/"+k:r["sha256"] for k,r in selected.items()}
    for p,c,pid in zip(json.loads(files[SCENES]),table(files,"cameras"),VIEWS,strict=True):
        t = p["timing"]
        require((p["id"],p["frame"],p["version"],p["orbit"],p["url"])==
                (pid,"RIGHT","v1.9",int(c["orbit"]),c["cdr"]) and
                p["samples"]==p["header_bytes"]==5064 and p["lines"]==52224 and
                p["bytes"]==5064*(2*52224+1) and c["sclk"]==t["spacecraft_clock_preroll_count"]
                and p["attached_exposure"]==c["label_ms"]+" <ms>" and
                Decimal(t["line_exposure_duration"])==1000*Decimal(c["exposure_s"]) and
                all(c[k]+"000Z"==t[k+"_date_time"] for k in ("start","stop")),"product identity")
        for ext,key in ((".xml","label"),(".lbl","header")):
            r = selected[pid+ext]
            require(r["sha256"]==p[key+"_sha256"] and int(r["bytes"])==p[key+"_bytes"],
                    "inconsistent product labels")
        assets["local/eimmart_images/"+pid+".IMG"] = p["image_sha256"]
    require(len(set(assets.values()))==18 and all(re.fullmatch("[0-9a-f]{64}",h)
            for h in assets.values()),"asset identity")
    return assets


def check_sensor(row,info):
    diff = []
    require(set(info["zero_height"])==set(VIEWS),"unexpected zero projection")
    for j,pid in enumerate(VIEWS,1):
        h = info["zero_height"][pid]
        start = round(float(row["l"+str(j)]))-200
        require(0<=start<=51824 and info["actual_line0"][j-1]==info["line0"][j-1]==start
                and h["inside"] is True and h["reason"]=="ok" and round(h["line"])-200==start,
                "wrong zero projection or starting row")
        for k in ("sample","line"):
            value = abs(h[k]-float(row[k[0]+str(j)]))
            require(value<=1e-6,f"unexpected zero projection discrepancy {pid} {k} {value!r} px")
            diff.append(value)
    return max(diff)


def orbit_geometry(files):
    public,summary = rows(files[WINDOW]),json.loads(files[SUMMARY])
    times = defaultdict(list)
    for r in table(files,"spots"):
        times[r["window"]].append(r["utc"])
    low,high,slack,margin,half,digits = [],[],[],[],[],[]
    population = []
    accepted = []
    nodes = set(LEVELS)
    for row,c in zip(public,table(files,"centers"),strict=True):
        t = times[c["window"]]
        require((row["site"],row["orbit"],row["lon_e_deg"],row["lat_n_deg"],
                 row["utc_first"],row["utc_last"],row["interpolated"],row["zero_visible"])==
                (c["window"],c["orbit"],c["lon_e"],c["lat_n"],min(t),max(t),"checked","1"),
                "window identity or time")
        borders = []
        for i in "12":
            s,l = float(row["s"+i]),float(row["l"+i])
            digits.extend(len(row[k+i].split(".")[-1]) for k in "sl")
            start = round(l)-200
            require(0<=start<=51824 and row["ok"+i]=="1" and row["reason"+i]=="ok","strip")
            half.append(.5-abs(l-round(l)))
            borders += [s-23.5,5023.5-s,l+.5,52223.5-l]
            slack += [float(row["line_min"+i])-start,start+399-float(row["line_max"+i])]
        difference = abs(float(row["zero_center_margin_px"])-min(borders))
        require(difference<=float(row["check_max_px"])+1.e-8 and min(borders)>64,"zero margin")
        margin.append(difference)
        for m in (0,64):
            (a,b), = json.loads(row[f"windows_{m}_m"])
            require(row[f"stable_{m}"]=="1" and -11000<=a<0<b<=11000 and
                    row[f"center_mask_{m}"]=="".join(str(int(a<=h<=b)) for h in LEVELS),
                    "sampled support")
            for k in ("center","box"):
                mask = row[f"{k}_mask_{m}"]
                require(len(mask)==89 and set(mask)<={"0","1"} and mask[44]==row[f"{k}_zero_{m}"]=="1"
                        and int(row[f"{k}_n_{m}"])==mask.count("1") and
                        all(v=="0" or row[f"center_mask_{m}"][i]==row[k+"_mask_0"][i]=="1"
                            for i,v in enumerate(mask)),"support nesting")
        nodes.intersection_update(h for h,v in zip(LEVELS,row["box_mask_64"],strict=True) if v=="1")
        low.append(a)
        high.append(b)
        if a < -4300 and b > 3450:
            population.append((int(row["orbit"]),float(row["lat_n_deg"])))
            accepted.append(row["site"])
    require(len(public)==364 and min(slack)>0 and min(half)>1e-6 and "9686-279-3" in accepted,
            "strip failure, rounding ambiguity or development interval")
    require(set(summary)=={"all",*map(str,TRACKS)},"summary roster")
    for key,s in summary.items():
        part = [r for r in public if key=="all" or r["orbit"]==key]
        require(len(part)==s["total"]==s["stable_64"]==s["interpolation"]["checked"],"tally")
        for field in ("center","box"):
            for guard in (0,64):
                masks = [r[f"{field}_mask_{guard}"] for r in part]
                require(sum(v.count("1") for v in masks)==s[f"{field}_nodes_{guard}"] and
                        masks.count("1"*89)==s[f"{field}_all_{guard}"],"mask tally")
    bands = []
    bounds = (23.59,23.8,24.01,24.22,24.43,24.64)
    for a,b in zip(bounds,bounds[1:]):
        pool = [o for o,x in population if a<=x<b and o!=9686]
        require(len(set(pool))>=5,"not enough orbits for greedy assignment")
        bands.append([len(pool),len(set(pool))])
    return dict(windows=len(public),min_decimal_places=min(digits),nearest_half_line_px=min(half),
                min_strip_margin_samples=min(slack),max_zero_center_margin_delta_px=max(margin),
                common_interval64_m=[max(low),min(high)],common_box_nodes64_m=sorted(nodes),
                interval_eligible=len(accepted),bands_without_dev_orbit=bands)


def check_artificial(row):
    zero = {pid:dict(inside=True,reason="ok",line=float(row[f"l{n}"]),sample=float(row[f"s{n}"]))
            for n,pid in enumerate(VIEWS,1)}
    origin = [round(v["line"])-200 for v in zero.values()]
    info = dict(zero_height=zero,line0=origin,actual_line0=origin.copy())
    zero[VIEWS[1]]["line"] += 5e-7
    require(0<check_sensor(row,info)<=1e-6,"sub-threshold projection difference")
    for obj,k,v in ((zero[VIEWS[0]],"sample",2e-6),(info["actual_line0"],0,1)):
        obj[k] += v
        try:
            check_sensor(row,info)
        except ValueError:
            obj[k] -= v
        else:
            raise ValueError("bad sensor accepted")


if __name__=="__main__":
    files = snapshot()
    hashes = fixed(files)
    assets = instruments(files)
    audit = orbit_geometry(files)
    check_artificial(rows(files[WINDOW])[0])
    compare("declarations.json",dict(static_only=True,official_review=False,assets_opened=False,
            commit=BASE,public_sha256=hashes,nonruntime_assets=len(assets),
            nonruntime_assets_sha256=sha(encode(assets)),**audit))
    print("PUBLIC DECLARATIONS",audit)
