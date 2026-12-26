"""Read public geometric support without kernels, image IO or SPICE."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = tuple(range(-11000,11001,250))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stations():
    """Keys equal eimmart_region/centers.csv window values. Masks remain strings."""
    with (HERE/"station_windows.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    out = {row["site"]:row for row in rows}
    require(len(out)==len(rows)==364,"station coverage")
    return out


def support(row, guard=64):
    """Return center transition brackets' feasible endpoints and sampled five-point heights."""
    require(guard in (0,64),"use guard 0 or 64")
    intervals = json.loads(row[f"windows_{guard}_m"])
    bits = row[f"box_mask_{guard}"]
    if not bits:
        return intervals,None
    require(len(bits)==89 and set(bits)<={"0","1"}, "bad box mask")
    return intervals, tuple(h for h,b in zip(LEVELS,bits,strict=True) if b=="1")


def check():
    rows = stations()
    with (HERE.with_name("eimmart_region")/"centers.csv").open(encoding="utf8") as f:
        centers = list(csv.DictReader(f))
    stats = json.loads((HERE/"station_summary.json").read_text("utf8"))
    require(list(rows)==[r["window"] for r in centers], "missing/reordered")
    for c in centers:
        r = rows[c["window"]]
        require((r["orbit"],r["lon_e_deg"],r["lat_n_deg"])==(c["orbit"],c["lon_e"],c["lat_n"]),
                "recentered")
        if r["zero_visible"]=="1":
            u1,v1,u2,v2 = (float(r[k]) for k in ("s1","l1","s2","l2"))
            margin = min(min(u-23.5,5023.5-u,v+.5,52223.5-v) for u,v in ((u1,v1),(u2,v2)))
            require(abs(margin-float(r["zero_center_margin_px"]))<.01, "zero exact margin")
        for m in (0,64):
            runs, box = support(r,m)
            center = r[f"center_mask_{m}"]
            require(all(-11000<=a<=b<=11000 for a,b in runs) and
                    all(b<c for (_,b),(c,_) in zip(runs,runs[1:])), "unordered runs")
            require(center=="".join("1" if any(a<=h<=b for a,b in runs) else "0" for h in LEVELS),
                    "node/interval mismatch")
            for mode in ("center","box"):
                mask = r[f"{mode}_mask_{m}"]
                if not mask:
                    require(mode=="box" and box is None and r["interpolated"]!="checked","missing")
                    continue
                require(mask[44]==r[f"{mode}_zero_{m}"] and mask.count("1")==int(r[f"{mode}_n_{m}"]),
                        "count mismatch")
                for i,ok in enumerate(mask):
                    if ok=="1":
                        require(center[i]==r[f"{mode}_mask_0"][i]=="1", "bad nesting")
    for group,data in stats.items():
        cohort = [r for r in rows.values() if group=="all" or r["orbit"]==group]
        require(len(cohort)==data["total"], "group size")
        for m in (0,64):
            for mode in ("center","box"):
                masks = [r[f"{mode}_mask_{m}"] for r in cohort]
                for key,val in (("all",masks.count("1"*89)),("unknown",masks.count("")),
                                ("any",sum("1" in b for b in masks)),
                                ("zero",sum(b[44:45]=="1" for b in masks)),
                                ("nodes",sum(b.count("1") for b in masks))):
                    require(data[f"{mode}_{key}_{m}"]==val, "summary mismatch")
    for m in (0,64):
        windows = [support(row,m) for row in rows.values()]
        shared = set(LEVELS)
        for intervals,box in windows:
            shared.intersection_update(box or ())
        print("guard",m,"shared five-point nodes",sorted(shared))
        if all(len(runs)==1 for runs,_ in windows):
            print("common center endpoints",max(runs[0][0] for runs,_ in windows),
                  min(runs[0][1] for runs,_ in windows))


if __name__=="__main__":
    check()
