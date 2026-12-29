"""R338 public replay. Python standard library only. No photos or models."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("fixed", "photo", "axis", "adaptive")
TAGS = ("split", "cut", "extinct", "again", "any_split", "any_cut", "near_event")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def eq(a, b, tolerance=1.e-7):
    require(math.isclose(a, b, abs_tol=tolerance, rel_tol=1.e-10), (a, b))


def table(name, keys, n):
    rows = {}
    with (HERE/(name+".csv")).open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(k) for k in keys.split())
            require(key not in rows, key)
            rows[key] = {k:float(v) for k, v in row.items() if v}
    require(len(rows) == n, name)
    return rows


def check_counts(t, suffix, keys, n):
    for k, r in table("check_count/"+suffix, keys, n).items():
        for name, v in r.items():
            require(v == t[k][name], (k, name))


def parts(total, rows, fields):
    for key in fields.split():
        eq(total.get(key, 0.), sum(r.get(key, 0.) for r in rows))


def photos():
    g = table("geometry", "arm layer", 24)
    c = table("photo", "arm subset scale baseline", 200)
    check_counts(g, "geometry", "arm layer", 20)
    check_counts(c, "photo", "arm subset scale baseline", 120)
    for a in ("sgbm", "init", *ARMS):
        for layer, n in zip(("main", "fine", "middle", "coarse"), (75660, 50703, 17172, 7785)):
            r = g[a, layer]
            require(n == r["n"] == r["answered"]+r["missing"] and
                    0 <= r["within_px"] <= r["in_metre"] <= r["answered"], a)
        parts(g[a, "main"], [g[a, z] for z in ("coarse", "middle", "fine")],
              "n answered missing in_metre within_px")
    states = ("missing", "outside", "hidden", "partial", "front")
    for k, r in c.items():
        n = r["n"]
        require(n == r["comparable"]+r["invalid"] == sum(r[tag] for tag in states), k)
        require(0 <= r["passed"] <= r["high"] <= r["comparable"] and
                r["passed"] == sum(r["pass_"+tag] for tag in states), k)
        require(r["pass_both_front"] <= min(r["pass_front"], r["both_front"]) and
                r["pass_px"] <= min(r["passed"], r["within_px"]), k)
        if n:
            eq(r["rate"], r["passed"]/n)
        else:
            require("rate" not in r, k)
    for a in ("init", *ARMS):
        for scale in ("DN", "sqrt"):
            for b in ("sgbm", "init"):
                sub = {k[1]:v for k, v in c.items() if (k[0], k[2], k[3]) == (a, scale, b)}
                x = sub["rescued"]
                eq(x["n"], g[a, "coarse"]["in_metre"])
                eq(x["within_px"], g[a, "coarse"]["within_px"])
                eq(x["n"]+sub["unrescued"]["n"], 7785)
                eq(sub["in_init"]["n"]+sub["lost"]["n"], 3)
                fields = " ".join(k for k in x if k != "rate")
                parts(x, [sub["new"], sub["in_init"]], fields)
                parts(x, [sub["to_px"], sub["not_px"]], fields)
                if a in ARMS:
                    parts(x, [sub["all_four"], sub["outside_common"]], fields)
                    eq(sub["all_four"]["n"], 1861)
    return g, c


def ancestry():
    t = table("roots", "arm scope state", 72)
    independent = json.loads((HERE/"check_line/totals.json").read_bytes())
    for a in ARMS:
        prev = independent[a]
        for scope in ("crop", "near", "assigned"):
            r = t[a, scope, "all"]
            states = [v for (arm, region, k), v in t.items() if (arm, region) == (a, scope) and k != "all"]
            parts(r, states, "roots links assigned events split_roots prunes pruned_roots extinct again leaves gen0 gen1 gen2")
            for v in [r]+states:
                eq(v["roots"]+v["events"]-v["prunes"], v["leaves"])
                eq(v["leaves"], v["gen0"]+v["gen1"]+v["gen2"])
                require(v["max_grid_px"] <= .01, a)
            for weight in ("leaf", "root"):
                w = lambda x: x["leaves"] if weight == "leaf" else x["roots"]-x["extinct"]
                eq(r[weight+"_avg"]*w(r), sum(w(v)*v.get(weight+"_avg", 0.) for v in states))
            eq(r["assigned"], 50701)
        x = t[a, "crop", "all"]
        for field in ("roots", "split_roots", "leaves", "extinct", "pruned_roots"):
            eq(x[field], prev[field])
        eq(x["again"], prev["split_again"])
        eq(t[a, "crop", "split_partial"]["roots"], prev["partial"])
        eq(t[a, "crop", "split_extinct"]["roots"], prev["extinct_split"])
        for j in range(3):
            eq(x["gen"+str(j)], prev["leaf_gen012"][j])
        for field, name in (("leaf", "SO3"), ("root", "SO3_surviving_root_mean")):
            ref = prev["degrees_N_mean_p50_p90_p99_max"][name]
            for j, stat in enumerate(("avg", "p50", "p90"), 1):
                eq(x[field+"_"+stat], ref[j])
    return t


def risk(t):
    results = table("loss", "arm unit exposure group", 240)
    for (a, unit, tag, group), r in results.items():
        if not r["n"]:
            continue
        require(r["missing"] == 0, "E062 support")
        eq(r["raw_change"], r["fixed_change"]+r["control_change"])
        for ref in ("raw", "init", "fixed"):
            require(r[ref+"_bad"]+r[ref+"_better"] <= r[ref+"_valid"] == r["n"], group)
            eq(r[ref+"_rate"], r[ref+"_bad"]/r["n"])
    for a in ARMS:
        for unit in ("point", "x4"):
            full = results[a, unit, "all", "all"]
            eq(full["n"], 50703 if unit == "point" else 47778)
            eq(full["control_bad"], results["fixed", unit, "all", "all"]["raw_bad"])
            for tag in TAGS+("angle",)+(("state",) if unit == "point" else ()):
                groups = {k[3]:v for k, v in results.items() if k[:3] == (a, unit, tag)}
                parts(full, groups.values(), "n missing raw_bad raw_better init_bad fixed_bad control_bad")
                for field in ("cap_mm", "sgbm_mm", "raw_change", "fixed_change", "init_change", "control_change"):
                    eq(full[field]*full["n"], sum(v.get(field, 0)*v["n"] for v in groups.values()))
                if tag == "state":
                    for k, v in groups.items():
                        eq(v["n"], 2 if k == "no_root" else t[a, "near", k]["assigned"])
                if tag not in TAGS or not groups["yes"]["n"] or not groups["no"]["n"]:
                    continue
                y, z = groups["yes"], groups["no"]
                def gap(key):
                    return y[key]-z[key]
                control = y["control_bad"]/y["n"]-z["control_bad"]/z["n"]
                yield dict(arm=a, unit=unit, exposure=tag, yes=int(y["n"]), no=int(z["n"]),
                           unknown=int(groups["unknown"]["n"]), raw_pp=100*gap("raw_rate"),
                           init_pp=100*gap("init_rate"), fixed_pp=100*gap("fixed_rate"),
                           control_pp=100*control, excess_pp=100*(gap("raw_rate")-control),
                           raw_mm=gap("raw_change"), fixed_mm=gap("fixed_change"))


def replay(write=False):
    if not write:
        for line in (HERE/"SHA256SUMS").read_text("utf8").splitlines():
            digest, filename = line.split("  ")
            data = (HERE/filename).read_bytes().replace(b"\r\n", b"\n")
            require(hashlib.sha256(data).hexdigest() == digest, filename)
    _, c = photos()
    rows = list(risk(ancestry()))
    case = table("cases", "case", 4)
    for k, sub, field in (("returned_no_gain", "rescued", "no_gain"),
                          ("still_gross_passed", "unrescued", "passed")):
        eq(case[k,]["count"], c["adaptive", sub, "DN", "sgbm"][field])
    t = table("loss", "arm unit exposure group", 240)
    eq(case["no_local_event_worse",]["count"], t["adaptive","point","near_event","no"]["fixed_bad"])
    eq(case["near_split_better",]["count"], t["adaptive","point","any_split","yes"]["fixed_better"])
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(v, ".9g") if isinstance(v, float) else v for k, v in row.items()})
    new = buf.getvalue().encode()
    path = HERE/"risk.csv"
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(new)
    require(path.read_bytes().replace(b"\r\n", b"\n") == new, "risk table")
    print("R338 public replay PASS", len(rows), "contrasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true", help="create risk.csv only if absent")
    replay(p.parse_args().write)
