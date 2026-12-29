"""R306, public summary replay. Python 3.12 standard library only."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from math import fsum, isclose

HERE = Path(__file__).resolve().parent
KEYS = ("point", "x4", "y4", "x16", "y16")
PAIRS = [s+"_"+label for s in "ABC" for label in ("30", "270")]
SHARED = [s+"_shared" for s in "ABC"]


def need(test, tag):
    if not test:
        raise ValueError(tag)


def eq(a, b):
    need(isclose(float(a), float(b), rel_tol=1.e-10, abs_tol=1.e-8), (a, b))


def read(name, cols, expected):
    with (HERE/(name+".csv")).open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    table = {}
    for r in records:
        key = tuple(r[k] for k in cols.split())
        if name == "joint":
            need(r.pop("scope") == "single", "joint scope")
        for k in r.keys()-set(cols.split()):
            if r[k]:
                r[k] = float(r[k])
        table[key] = r
    need(len(records) == len(table) == expected, name)
    return table


def verify(t):
    r, c, m, u, j = (t[k] for k in ("replay", "coverage", "moments", "updates", "joint"))
    old = read("../../records/E059/trials", "area pair method", 594)
    checks = read("check/check", "area pair method axis", 120)
    for (area, site, pair, method), v in r.items():
        for col, val in v.items():
            if col not in ("area", "site", "pair", "method") and val != "":
                eq(val, old[area, pair, method][col])
    for (area, site), v in c.items():
        eq(v["q"], v["both"]+v["only30"]+v["only270"]+v["none"])
        eq(v["union"], v["q"]-v["none"])
        eq(v["q"], v["both_fine"]+v["fine30_only"]+v["fine270_only"]+v["no_fine"])
        eq(v["fineU"], r[area, site, site+"_U", "raw"]["n_f"])
        for lamp in ("30", "270"):
            eq(v["both_fine"]+v["fine"+lamp+"_only"], r[area, site, site+"_"+lamp, "raw"]["n_f"])
    for area, counts in (("full", (1420202, 897069, 60121)), ("lower", (1348608, 861420, 47893))):
        for k, count in zip(("n", "n_f", "n_g"), counts):
            eq(sum(r[area, p[0], p, "raw"][k] for p in PAIRS), count)
    for (area, pair, method, axis), row in checks.items():
        for k in ("n", "mae_mm", "hit", "hit_sum_mm"):
            eq(row[k], m["single", pair, axis, method][k])
    for (scope, pair, axis, method), v in m.items():
        eq(v["mse"], v["bias"]**2+v["var"])
        need(v["n"] > 0 and 0 <= v["double_hit"] <= v["hit"] <= v["n"], "counts")
        need(-1.e-8 <= v["excess_sum_mm"] <= v["hit_sum_mm"]+1.e-8 and
             v["hit_sum_mm"] <= v["n"]*v["mae_mm"]+1.e-8, "tail")
        need(0 <= v["cap20"] <= v["cap100"] <= v["cap1000"] <= v["mae_mm"]+1.e-8, "caps")
        if axis != "point":
            eq(v["mae_mm"], 2*(v["A"]-v["C"]))
            eq(v["bias"], v["mean_j"]-v["mean_i"])
            eq(v["var"], v["var_i"]+v["var_j"]-2*v["cov"])
            eq(v["corr"], v["cov"]/(v["var_i"]*v["var_j"])**.5)
        if scope == "single":
            oldrow = r["lower", pair[0], pair, method]
            eq(v["n"], oldrow["n_f" if axis == "point" else axis+"_n"])
            eq(v["mae_mm"], oldrow["mae_f_mm" if axis == "point" else axis+"_mm"])
            if axis == "point":
                eq(v["hit"], oldrow["fine_bad"])
        if scope == "both":
            for suffix in ("_30", "_270"):
                eq(v["n"], m["both", pair[0]+suffix, axis, "raw"]["n"])
            if axis == "point":
                eq(v["n"], c["lower", pair[0]]["both_fine"])
        if scope == "same_start":
            eq(v["n"], m["same_start", pair, "x4", "raw"]["n"])
        if scope == "single" and method in ("M", "H"):
            cells = [j[pair, axis, cell] for cell in ("neither", "M_only", "H_only", "both")]
            eq(v["n"], sum(cell["n"] for cell in cells))
            eq(v["hit"], sum(cell["n"] for cell in cells if cell["cell"] in (method+"_only", "both")))
            for arm in ("pc", method):
                eq(m[scope, pair, axis, arm]["mae_mm"]*v["n"], fsum(cell[arm+"_sum"] for cell in cells))
            for cell in cells:
                eq(cell[method+"_sum"]-cell["pc_sum"], cell[method+"_pos"]+cell[method+"_neg"])
    for (scope, pair, axis, change), v in u.items():
        eq(v["pos_sum"]+v["neg_sum"], v["delta_sum"])
        eq(v["delta_sum"]/v["n"], v["delta_mae"])
        eq(v["abs_update"]-v["recovered"], v["delta_mae"])
        eq(v["update_sq"]+v["cross"], v["delta_mse"])
        if change != "all":
            continue
        x, y = [m[scope, pair, axis, mode] for mode in ("raw", "pc")]
        eq(y["n"], x["n"])
        eq(x["n"], v["n"])
        eq(y["mae_mm"]-x["mae_mm"], v["delta_mae"])
        eq(y["mse"]-x["mse"], v["delta_mse"])
        if scope == "single" and axis != "point":
            for k in ("n", "delta_sum", "pos_sum", "neg_sum", "improved", "worsened"):
                eq(v[k], u[scope, pair, axis, "J_gt"][k]+u[scope, pair, axis, "J_le"][k])
    for (site, axis, method), v in t["sharing"].items():
        eq(v["mse_between"], v["var30"]+v["var270"]-2*v["cov"]+(v["mean30"]-v["mean270"])**2)
        for lamp in ("30", "270"):
            a = m["both", site+"_"+lamp, axis, method]
            eq(v["mean"+lamp], a["bias"])
            eq(v["var"+lamp], a["var"])
            eq(v["n"], a["n"])


def mean(rows, expr, policy):
    weights = [1 if policy == "equal" else row["n"] for row in rows]
    return fsum(w*expr(row) for row, w in zip(rows, weights, strict=True))/sum(weights)


def levels(t):
    for scope in ("single", "both", "same_start"):
        for axis in KEYS[1:] if scope == "same_start" else KEYS:
            for method in (("raw", "pc") if scope == "same_start" else ("raw", "pc", "M", "H", "F")):
                pairs = SHARED if scope == "both" and method not in ("raw", "pc") else PAIRS
                records = [t["moments"][scope, p, axis, method] for p in pairs]
                for policy in ("equal", "pool"):
                    row = dict(scope=scope, axis=axis, method=method, weighting=policy,
                               n=int(sum(a["n"] for a in records)), hit=int(sum(a["hit"] for a in records)))
                    cols = ["mae_mm", "mse", "var", "cap20", "cap100", "cap1000"]
                    if axis != "point":
                        cols += ["A", "C", "corr", "cov", "var_i", "var_j"]
                    for key in cols:
                        row[key] = mean(records, lambda a:a[key], policy)
                    row["bias_sq"] = mean(records, lambda a:a["bias"]**2, policy)
                    row["hit_loss"] = mean(records, lambda a:a["hit_sum_mm"]/a["n"], policy)
                    row["excess"] = mean(records, lambda a:a["excess_sum_mm"]/a["n"], policy)
                    yield row


def tails(t):
    for axis in KEYS:
        for method in ("M", "H"):
            data = []
            for p in PAIRS:
                cells = [t["joint"][p, axis, k] for k in ("neither", "M_only", "H_only", "both")]
                active = [a for a in cells if a["cell"] in (method+"_only", "both")]
                main = t["moments"]["single", p, axis, method]
                def delta(a):
                    return a[method+"_sum"]-a["pc_sum"]
                data.append(dict(n=main["n"], hit=main["hit"], double_hit=main["double_hit"],
                    only=active[0]["n"], shared=active[1]["n"], neither=cells[0]["n"],
                    net=sum(map(delta, cells)), net_hit=sum(map(delta, active)), neither_net=delta(cells[0]),
                    pos=sum(a[method+"_pos"] for a in cells), pos_hit=sum(a[method+"_pos"] for a in active),
                    loss=sum(a[method+"_sum"] for a in cells), loss_hit=main["hit_sum_mm"],
                    excess=main["excess_sum_mm"]))
            for policy in ("equal", "pool"):
                row = dict(axis=axis, method=method, weighting=policy)
                for k in ("n", "hit", "double_hit", "only", "shared", "neither"):
                    row[k] = int(sum(a[k] for a in data))
                for k in ("net", "net_hit", "neither_net", "pos", "pos_hit", "loss", "loss_hit", "excess"):
                    row[k] = mean(data, lambda a:a[k]/a["n"], policy)
                row.update(net_rest=row["net"]-row["net_hit"],
                           frac_net=row["net_hit"]/row["net"] if row["net"] > 0 else None,
                           frac_pos=row["pos_hit"]/row["pos"], frac_loss=row["loss_hit"]/row["loss"])
                # A separate conditional number. Never use it for the full-set additive identity.
                clean = [dict(n=a["neither"], delta=a["neither_net"]) for a in data]
                row["neither_cond"] = mean(clean, lambda a:a["delta"]/a["n"], policy)
                yield row


def verdict(dt, dd, dk):
    if dt <= 1.e-8:
        return None, "no_increase"
    return dd/dt, "pass" if dd+.00000001 >= .75*dt and dk <= 1.e-8 else "fail"


def light(t):
    source = read("light30", "site scope lag method", 84)
    alt = read("check/strong4", "station method", 6)
    for (site, scope, lag, arm), a in source.items():
        n = a["n"]
        need(0 < n <= a["centres"], "lamp set")
        eq(a["centres"], {"A":55205, "B":5521, "C":24879}[site] if scope.startswith("strong")
           else t["coverage"]["lower", site]["both_fine"])
        eq(n, source[site, scope, lag, "raw"]["n"])
        if scope.endswith("_start"):
            eq(n, source[site, scope, "4", arm]["n"])
            need(n <= source[site, scope[:-6], lag, arm]["n"], "start subset")
        if scope.startswith("strong"):
            need(n <= source[site, scope.replace("strong", "both"), lag, arm]["n"], "strong subset")
        eq(a["T"], (a["mse30"]+a["mse270"])*.5)
        eq(a["T"], a["D"]+a["K"])
        eq(a["T"], a["avg_mse"]+a["D"]*.5)
        eq(a["D"], a["diff_bias2"]+a["diff_var"])
        eq(a["K"], a["bias_prod"]+a["covariance"])
        eq(a["bias_prod"], a["mean30"]*a["mean270"])
        eq(a["diff_bias2"], .5*(a["mean30"]-a["mean270"])**2)
        if scope == "both" and lag in ("4", "16"):
            z = t["sharing"][site, "x"+lag, arm]
            eq(n, z["n"])
            eq(2*a["D"], z["mse_between"])
            eq(a["covariance"], z["cov"])
            for lamp in ("30", "270"):
                eq(a["mse"+lamp], t["moments"]["both", site+"_"+lamp, "x"+lag, arm]["mse"])
        if scope == "strong" and lag == "4":
            ref = alt[site, arm]
            for k, label in [("mse30", "mse30_mm2"), ("mse270", "mse270_mm2"), ("K", "cross_mm2"), ("n", "n")]:
                eq(a[k], ref[label])
    for scope in ("strong", "both", "strong_start", "both_start"):
        for h in (("4", "16") if scope.endswith("_start") else ("1", "2", "4", "8", "16")):
            for label in ("A", "B", "C", "equal", "pool"):
                by_arm = {}
                for arm in ("raw", "pc"):
                    data = [source[s, scope, h, arm] for s in (label if label in "ABC" else "ABC")]
                    by_arm[arm] = {k:mean(data, lambda a:a[k], label) for k in
                                   ("T", "D", "K", "avg_mse", "diff_bias2", "diff_var", "bias_prod", "covariance")}
                raw, pc = by_arm["raw"], by_arm["pc"]
                row = dict(scope=scope, lag=h, unit=label, n=int(sum(a["n"] for a in data)),
                           T_raw=raw["T"], T_pc=pc["T"], D_raw=raw["D"], K_raw=raw["K"])
                row.update({"d_"+k:pc[k]-raw[k] for k in raw})
                row["ratio"], row["verdict"] = verdict(row["d_T"], row["d_D"], row["d_K"])
                yield row


def changes(t):
    for axis in KEYS:
        for flag in (("all",) if axis == "point" else ("all", "J_gt", "J_le")):
            vals = [t["updates"]["single", p, axis, flag] for p in PAIRS]
            row = dict(axis=axis, group=flag)
            for k in ("n", "improved", "worsened"):
                row[k] = int(sum(a[k] for a in vals))
            for k in ("delta_mae", "abs_update", "recovered", "update_sq", "cross", "delta_mse"):
                row[k+"_pool"] = mean(vals, lambda a:a[k], "pool")
                row[k+"_equal"] = mean(vals, lambda a:a[k], "equal")
            yield row


def encode(table):
    f = io.StringIO()
    fields = list(dict.fromkeys(k for r in table for k in r))
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k:format(v, ".11g") if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue().encode()


def public(write):
    t = {"coverage":read("coverage", "area site", 9),
         "replay":read("replay", "area site pair method", 135),
         "moments":read("moments", "scope pair axis method", 303),
         "updates":read("updates", "scope pair axis change", 132),
         "joint":read("joint", "pair axis cell", 120),
         "sharing":read("sharing", "site axis method", 30)}
    verify(t)
    for name, gen in (("levels", levels), ("tails", tails), ("changes", changes), ("contrast30", light)):
        data = list(gen(t))
        path = HERE/(name+".csv")
        raw = encode(data)
        if write and not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        need(path.read_bytes().replace(b"\r\n", b"\n") == raw, name)
        print(name, len(data), "OK")
        if name == "contrast30":
            for r in data:
                if r["unit"] == "equal" and r["lag"] in ("4", "16"):
                    print(r["scope"], r["lag"], r["n"], *(round(r[k], 5) for k in
                          ("d_T", "d_D", "d_K", "ratio")), r["verdict"])
    print("R306 public replay PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="create missing derived tables only")
    args = parser.parse_args()
    if not args.write:
        for line in (HERE/"SHA256SUMS").read_text("utf8").splitlines():
            h, name = line.split("  ")
            need(sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, name)
    public(args.write)
