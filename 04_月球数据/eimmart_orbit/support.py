"""Read public geometric support without kernels, image IO or SPICE."""
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = tuple(range(-11000,11001,250))
LEVELS_M = LEVELS
CENTER_KEYS = ("site", "orbit", "utc_first", "utc_last", "lon_e_deg", "lat_n_deg")
ORDER = "725d42423f03d1f12a67f9cac922604dd33b75df91710029d51d746dc74bff36"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Window:
    """Same public field names, types and order as next_orbit.support.Window."""
    site: str
    orbit: int
    lon_e_deg: float
    lat_n_deg: float
    windows_64_m: tuple[tuple[float, float], ...]
    stable_64: bool
    center_mask_64: str
    box_mask_64: str
    interpolated: str


def _nodes(row, kind):
    bits = row[kind+"_mask_64"]
    require(len(bits)==len(LEVELS) and set(bits)<={"0","1"}, "invalid "+kind+" mask")
    nodes = {h for h,bit in zip(LEVELS,bits,strict=True) if bit=="1"}
    require(len(nodes)==int(row[kind+"_n_64"]) and row[kind+"_zero_64"]==str(int(0 in nodes)),
            "inconsistent "+kind+" count")
    return nodes


def read_windows(source=None) -> dict[str, Window]:
    """Read only the locked E020 order from the default CSV, a path or a text stream."""
    if source is None:
        source = HERE/"station_windows.csv"
    if not hasattr(source,"read"):
        with Path(source).open(encoding="utf-8-sig",newline="") as f:
            return read_windows(f)
    rows = list(csv.DictReader(source))
    require(len(rows)==364, "wrong E020 station count")
    try:
        body = "\n".join("|".join(r[k] for k in CENTER_KEYS) for r in rows).encode("ascii")
        require(hashlib.sha256(body).hexdigest()==ORDER, "wrong E020 station order or identity")
        result = {}
        for r in rows:
            site = r["site"]
            runs = tuple((float(a),float(b)) for a,b in json.loads(r["windows_64_m"]))
            require(site not in result and r["stable_64"] in ("0","1")
                    and all(-11000<=a<=b<=11000 for a,b in runs)
                    and all(b<c for (_,b),(c,_) in zip(runs,runs[1:])), "invalid ranges "+site)
            center = _nodes(r,"center")
            require(center=={h for h in LEVELS if any(a<=h<=b for a,b in runs)},
                    "center interval/mask mismatch "+site)
            state = r["interpolated"]
            if state=="checked":
                require(_nodes(r,"box")<=center, "box outside center support "+site)
            else:
                require(state in ("no_center_root","seed_line_interval_incomplete")
                        and all(r["box_"+k+"_64"]=="" for k in ("mask","n","zero")),
                        "invalid missing support "+site)
            result[site] = Window(site,int(r["orbit"]),float(r["lon_e_deg"]),float(r["lat_n_deg"]),
                                  runs,r["stable_64"]=="1",r["center_mask_64"],r["box_mask_64"],state)
        return result
    except (KeyError,TypeError,UnicodeError) as exc:
        raise ValueError("malformed E020 support table") from exc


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
    typed = read_windows()
    require(list(typed)==list(rows), "typed station order")
    for key, row in rows.items():
        w = typed[key]
        require([list(pair) for pair in w.windows_64_m]==support(row)[0]
                and w.stable_64 and w.interpolated=="checked", "prediction bounds "+key)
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
