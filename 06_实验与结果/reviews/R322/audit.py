"""只读公开文件，独立复算主假设、分母、下界方向及贡献恒等式。无需照片、编译或 NumPy。"""
import csv
import hashlib
import json
import math
from pathlib import Path

D = Path(__file__).resolve().parent
P = D.parents[1]/"records"


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["pair"], row["area"], row["method"]


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)


def main():
    seal = json.loads((D/"seal.json").read_bytes())
    summary = json.loads((D/"summary.json").read_bytes())
    check(summary["seal"] == digest(D/"seal.json"), "seal")
    for name, expected in seal["config"]["source"].items():
        check(digest(D/name) == expected, name)
    for name, expected in seal["config"]["upstream"].items():
        check(digest(P/name/"predictions.json") == expected, name)
    check(len(seal["files"]) == 18 and all(a["n"] == sum(a["lamps"])
          for a in seal["files"].values()), "file coverage")
    data = rows(D/"trials.csv")
    parts = rows(D/"contributions.csv")
    gates = rows(D/"gates.csv")
    lookup = {key(r): r for r in data}
    check(len(lookup) == len(data) == 252 and len(parts) == 108 and len(gates) == 45, "table lengths")
    old = 0
    for n in (59, 60):
        for r in rows(P/f"E0{n}/trials.csv"):
            if key(r) in lookup:
                new = lookup[key(r)]
                check(all(close(v, r[k]) for k, v in new.items()
                          if k in r and k not in ("area", "method", "pair") and v), key(r))
                old += 1
    check(old == 198, "legacy cross-check")
    for r in gates:
        n = int(r["n"])
        for col in ("steps", "mask"):
            check(sum(int(r[col+str(i)]) for i in range(4)) == n, "gate")
        check(0 <= float(r["max_abs_px"]) <= .80000000001, "step")
        single = r["zone"] == "lower_fine"
        a = lookup[r["pair"], "lower" if single else r["zone"], r["method"]]
        check(int(a["n_f" if single else "n"]) == n, "gate denominator")
    for (pair, area, m), r in lookup.items():
        union = pair.endswith("_U")
        if not union:
            check(int(r["gross"]) == int(r["new_bad"])+int(r["keep_bad"]), "migration")
        if m in ("E", "G", "U", "N0"):
            lb = lookup[pair, area, "LB"]
            for col in ("mae_mm", "gross", "all_x4_mm", "all_y4_mm", "mae_f_mm", "x4_mm",
                        "y4_mm", "fine_bad", "keep_bad", "new_bad"):
                if lb[col]:
                    check(float(lb[col]) <= float(r[col])+1.e-9, (pair, area, col))
        if area != "lower" or union:
            continue
        for axis, field, count in (("z", "mae_f_mm", "n_f"), ("x", "x4_mm", "x4_n"),
                                   ("y", "y4_mm", "y4_n")):
            g = [a for a in parts if a["axis"] == axis and a["pair"] == pair]
            check(sum(int(a["n"]) for a in g) == int(r[count]), count)
            check(close(math.fsum(float(a[m]) for a in g), r[field]), field)
            check(all(a["E"] == a["G"] == a["U"] for a in g if a["dual"] == "0"), "one lamp")
    for zone in ("lower", "upper", "full"):
        for unit, k in (("six", 6), ("union", 3)):
            for m, value in summary[zone][unit].items():
                block = [r for (p, a, j), r in lookup.items()
                         if a == zone and j == m and (p.endswith("_U") == (k == 3))]
                check(len(block) == k, "k")
                for col, num in value.items():
                    if col.endswith("xy_mm"):
                        calc = math.fsum(float(r[col.replace("xy", axis+"4")])
                                         for r in block for axis in "xy")/(2*k)
                    elif col.endswith("_mm"):
                        calc = math.fsum(float(r[col]) for r in block)/k
                    else:
                        calc = sum(int(r[col]) for r in block)
                    check(close(calc, num), (zone, unit, col))
    t = summary["lower"]["six"]
    for m in ("N0", "U", "G", "pc", "H", "raw"):
        delta = {col: t["E"][col]-t[m][col] for col in ("mae_f_mm", "xy_mm", "fine_bad")}
        print("E minus", m, delta)
    primary = all(t["E"][k] < t[m][k] for k in ("mae_f_mm", "xy_mm")
                  for m in ("N0", "U")) and t["E"]["fine_bad"] <= t["N0"]["fine_bad"]
    alt = all(t["E"][k] <= t[m][k] for k in ("mae_f_mm", "xy_mm") for m in ("pc", "H"))
    check(primary == summary["primary"] and alt == summary["both_metrics_vs_pc_H"], "tests")
    print(old, "old rows", len(data), "new rows, primary", primary, "vs pc & H", alt)


if __name__ == "__main__":
    main()
