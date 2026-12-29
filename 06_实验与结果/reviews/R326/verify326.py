"""Verify R326 grouped facts and reconstruct summaries, no images or NumPy."""
import argparse
import csv
from hashlib import sha256
from math import fsum, isclose, isfinite, sqrt
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITES = ("A", "B", "C")
GROUPS = ("1", "2", "3", "4")
BASIC = ("all", "third", "missing", "outside", "noQ", "common", "removed")
DOMAINS = ("main", "local", "proxy")
SPLITS = ("pooled", "station")
CUTS = ("q25", "q50", "q75")
EPS = 1.e-8


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def eq(a, b):
    need(isclose(a, b, abs_tol=EPS, rel_tol=1.e-10), (a, b))


def source(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_table():
    rows = {}
    for row in source(HERE/"moments.csv"):
        k = tuple(row.pop(label) for label in ("scope", "split", "group", "site"))
        n = int(row.pop("n"))
        need(k not in rows and n >= 0, k)
        row = {label:float(v) for label, v in row.items() if v}
        need(all(map(isfinite, row.values())), k)
        rows[k] = dict(n=n, **row)
    need(len(rows) == len(SITES)*(len(BASIC)+len(DOMAINS)*len(SPLITS)*4), "rows")
    return rows


def metrics(r):
    if not r["n"]:
        return
    for arm in ("raw", "pc", "u"):
        m = arm+"_"
        for lamp in ("30", "270"):
            a, b = r[m+"mae"+lamp], r[m+"mse"+lamp]
            need(a >= 0 and a*a <= b+EPS, m+lamp)
        r[m+"mae"] = .5*(r[m+"mae30"]+r[m+"mae270"])
        r[m+"T"] = .5*(r[m+"mse30"]+r[m+"mse270"])
        eq(r[m+"T"], r[m+"K"]+r[m+"D"])
        need(r[m+"T"]+EPS >= abs(r[m+"K"]), m)
    for k in ("mae30", "mae270", "mae", "T", "D", "K"):
        r["d_"+k] = r["pc_"+k]-r["raw_"+k]
    eq(r["d_T"], r["d_K"]+r["d_D"])
    for key in ("K", "D"):
        eq(r["d_"+key], r["u_"+key]+r["cross_"+key])
    if "coupling" in r:
        for key in ("T", "K"):
            eq(r["d_"+key], r["rest_"+key]+r["coupling"])
    eq(r["u_sum2"], 2*(r["u_T"]+r["u_K"]))
    rms = sqrt(r["u_sum2"])
    r["rms_sum"] = rms
    for key in ("K", "T"):
        if rms > 0 and r["d_"+key] > EPS:
            r["min_"+key] = r["d_"+key]/rms
    if r["d_T"] > EPS:
        r["ratio"] = r["d_D"]/r["d_T"]
        r["joint75"] = "pass" if r["d_D"]+EPS >= .75*r["d_T"] and r["d_K"] <= EPS else "fail"
    else:
        r["joint75"] = "no_increase"


def combine(rows, equal=False):
    live = [r for r in rows if r["n"]]
    n = sum(r["n"] for r in live)
    if not n or (equal and len(live) != len(rows)):
        return {"n":0}
    cols = set.intersection(*(set(r) for r in live))
    w = [1 if equal else r["n"] for r in live]
    return dict(n=n, **{key:fsum(a*r[key] for a, r in zip(w, live, strict=True))/sum(w)
                        for key in sorted(cols-{"n", *CUTS})})


def partition(whole, parts):
    mix = combine(parts)
    need(whole["n"] == mix["n"], "count mismatch")
    for key, value in whole.items():
        if key not in CUTS:
            eq(value, mix[key])


def validate(t):
    for site, n in zip(SITES, (45822, 3841, 18118), strict=True):
        b = {g:t["base", "-", g, site] for g in BASIC}
        need(b["all"]["n"] == n, site)
        partition(b["all"], [b["third"], b["missing"]])
        partition(b["missing"], [b["outside"], b["noQ"]])
        partition(b["third"], [b["common"], b["removed"]])
        for domain in DOMAINS:
            for split in SPLITS:
                bins = [t[domain, split, i, site] for i in GROUPS]
                partition(b["third" if domain == "main" else "common"], bins)
                for row in bins:
                    q = [row[key] for key in CUTS]
                    need(0 <= q[0] <= q[1] <= q[2], "cuts")
                    first = "A" if split == "pooled" else site
                    for key in CUTS:
                        eq(row[key], t[domain, split, "1", first][key])
                field = "abs_proxy" if domain == "proxy" else "abs_c"
                for i, r in enumerate(bins):
                    if r["n"]:
                        z = [0., *q, float("inf")]
                        need(z[i]-EPS <= r[field] <= z[i+1]+EPS, "bin average")
    # Combine only primitive moments. Ratios, signs and bounds are computed last.
    for k in list(t):
        scope, split, group, site = k
        if site != "A":
            continue
        rows = [t[scope, split, group, s] for s in SITES]
        for label in ("equal", "pool"):
            record = combine(rows, label == "equal")
            if split == "pooled":
                record.update({key:rows[0][key] for key in CUTS})
            t[scope, split, group, label] = record
    for row in t.values():
        metrics(row)
    r = t["base", "-", "all", "equal"]
    need(r["n"] == 67781, "R306 count")
    for field, value in zip(("d_T", "d_D", "d_K"), (8.1192614054, 4.0818957006, 4.0373657048), strict=True):
        eq(r[field], value)


def independent(t):
    seen, diffs = set(), []
    for row in source(HERE/"check/recount.csv"):
        unit, split, g, a = (row[k] for k in ("station", "scheme", "group", "method"))
        s = "pool" if unit == "ALL" else unit
        scope, which = ("base", "-") if split == "base" else ("main", split)
        need(s in (*SITES, "pool") and a in ("raw", "pc"), "unit")
        need(g in (BASIC[:5] if scope == "base" else GROUPS), "group")
        key = (scope, which, g, s)
        r = t[key]
        need((*key, a) not in seen and r["n"] == int(row["n"]), "recount "+str(key))
        seen.add((*key, a))
        pairs = [(k, k+"_mm") for k in CUTS]
        for lamp in ("30", "270"):
            pairs.extend([(a+"_mae"+lamp, "mae"+lamp+"_mm"), (a+"_mse"+lamp, "mse"+lamp+"_mm2")])
        pairs.extend([(a+"_D", "diff_mm2"), (a+"_K", "cross_mm2")])
        for key, field in pairs:
            if key not in r:
                need(not row[field], field)
                continue
            v = float(row[field])
            eq(v, r[key])
            diffs.append(abs(v-r[key]))
    need(len(seen) == 104, "recount coverage")
    print("checked", len(seen), "rows, max absolute difference", max(diffs))

def summary(t):
    fields = ("n", "q25", "q50", "q75", "abs_c", "abs_proxy", "raw_mae", "pc_mae", "d_mae",
              "d_mae30", "d_mae270", "raw_T", "pc_T", "d_T", "raw_D", "pc_D", "d_D",
              "raw_K", "pc_K", "d_K", "ratio", "joint75", "u_T", "u_D", "cross_D", "u_K",
              "cross_K", "coupling", "rest_T", "rest_K", "rms_sum", "min_K", "min_T")
    for (scope, split, group, unit), r in t.items():
        yield dict(scope=scope, split=split, group=group, unit=unit, **{k:r.get(k) for k in fields})


def trends(t):
    for scope in DOMAINS:
        for split in SPLITS:
            for unit in (*SITES, "equal", "pool"):
                bins = [t[scope, split, i, unit] for i in GROUPS]
                row = dict(scope=scope, split=split, unit=unit, low=bins[0]["n"], high=bins[3]["n"])
                if row["low"] and row["high"]:
                    for k in ("d_mae", "d_mae30", "d_mae270", "d_T", "d_D", "d_K",
                              "coupling", "rest_T", "rest_K"):
                        row[k] = bins[-1][k]-bins[0][k]
                    row["both_positive"] = int(row["d_mae"] > EPS and row["d_K"] > EPS)
                    eq(row["d_T"], row["d_D"]+row["d_K"])
                    eq(row["d_K"], row["coupling"]+row["rest_K"])
                if all(r["n"] for r in bins):
                    for k in ("d_mae", "d_K"):
                        row["strict_"+k] = int(all(y[k] > x[k]+EPS for x, y in zip(bins, bins[1:])))
                yield row


def compare(name, data, write):
    rows = list(data)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = io.StringIO()
    w = csv.DictWriter(out, cols, lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    path = HERE/name
    content = out.getvalue().encode()
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(content)
    need(path.read_bytes().replace(b"\r\n", b"\n") == content, name)
    print(name, len(rows), "OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="create missing summary tables only")
    args = parser.parse_args()
    if not args.write:
        for line in (HERE/"SHA256SUMS").read_text("utf8").splitlines():
            digest, name = line.split("  ")
            need(sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, name)
    t = read_table()
    validate(t)
    independent(t)
    compare("summary.csv", summary(t), args.write)
    compare("trends.csv", trends(t), args.write)
    for r in trends(t):
        if r["split"] == "pooled" and r["unit"] in ("equal", "pool"):
            print(r["scope"], r["unit"], *(round(r[k], 5) for k in ("d_mae", "d_K", "coupling", "rest_K")))
    print("R326 PASS")


if __name__ == "__main__":
    main()
