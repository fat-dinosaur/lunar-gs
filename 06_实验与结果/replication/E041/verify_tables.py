"""Public arithmetic checks only. No local inputs, training, or third-party packages."""
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
SEEDS = range(41001, 41005)
MODES = ("free", "fixed")
STEPS = (0, 1, 10, 40, 80, 160)
BIAS = (0, 2, 5, 7)


def need(ok, key):
    if not ok:
        raise ValueError(key)


def close(a, b, key):
    need(abs(float(a) - float(b)) < 1e-11, key)


def table(name, columns, keys):
    out = {}
    with (ROOT / name).open(encoding="utf8", newline="") as fd:
        for row in csv.DictReader(fd):
            key = tuple(row[k] if k in {"mode", "scope", "field"} else int(row[k])
                        for k in columns.split())
            need(key not in out, key)
            out[key] = row
    need(set(out) == set(keys), name)
    return out


def main():
    dims = (SEEDS, range(8), MODES)
    f = table("readout/frames.csv", "seed arm mode step", product(*dims, STEPS))
    p = table("readout/pairs.csv", "seed arm mode scope",
              product(*dims, ("own", "paired", "strict")))
    d = table("cross/delta.csv", "seed arm mode", product(*dims))
    c = table("readout/checks.csv", "seed arm mode", product(*dims))
    bg = table("cross/background.csv", "seed field", product(SEEDS, ("label", "render")))
    summary = json.loads((ROOT / "readout/summary.json").read_text(encoding="utf8"))
    for k, row in f.items():
        need(tuple(map(int, (row[j] for j in ("core", "ring", "window", "local", "invalid"))))
             == (52, 500, 6400, 812, 0), k)
        close(float(row["core_z"])-float(row["ring_z"]), row["depth"], k)
        close(abs(float(row["depth"])-float(row["ref"])), row["error"], k)
        close(-10*math.log10(float(row["mse"])), row["psnr"], k)
        if k[2] == "fixed":
            need(int(row["moved"]) == 0, k)
    for k, row in d.items():
        first, last = f[k+(0,)], f[k+(160,)]
        close(float(last["error"])-float(first["error"]), row["error"], k)
        close(float(last["mae"])-float(first["mae"]), row["mae_grid"], k)
        close(float(last["local_mae"])-float(first["local_mae"]), row["inner"], k)
        local = 812*float(row["inner"]) + 656*float(row["surround"])
        close(local/1468, row["mae_local"], k)
        close((local+4932*float(row["outside"]))/6400, row["mae_grid"], k)
        need(float(c[k]["mse160"]) < float(c[k]["mse0"]), k)
        if k[2] == "free":
            need(float(c[k]["grad_dot_step"]) < 0, k)
    need(len(summary["gates"]) == 6, "gates")
    for test in summary["gates"]:
        m = test["mode"]
        passed = []
        for s in SEEDS:
            good = True
            for i in range(8):
                k = (s, i, m)
                pair = p[k+(test["scope"],)]
                delta = float(d[k]["error"])
                close(-delta, pair["gain"], k)
                if i in BIAS or i in (1, 6):
                    ok = delta <= (-0.05 if i in BIAS else 0.02)
                    need(str(ok) == pair["passed"] and pair["available"] == "True", k)
                    good &= ok
            if good:
                passed.append(s)
        need(passed == test["wins"] and test["denominator"] == 4, test["scope"])
        need([len(passed)-int(s in passed) for s in SEEDS] == test["leave_one_counts"], m)
        print(m, test["scope"], "pass", passed)
    rows = [d[s, i, "free"] for s, i in product(SEEDS, BIAS)]
    for region, n in (("inner", 812), ("surround", 656), ("outside", 4932), ("mae_grid", 6400)):
        values = [float(r[region]) for r in rows]
        print(region, "rises", sum(x > 0 for x in values),
              "weighted change (mm)", round(1000 * mean(values) * n / 6400, 4))
    for k, row in bg.items():
        close(float(row["half_difference"])+float(row["same_sign_overlap"]), row["pair_mae"], k)
        close(float(row["same_sign_overlap"])/float(row["pair_mae"]), row["overlap_share"], k)
        if k[1] == "render":
            close(float(row["initial_mae"])+mean(float(d[k[0], i, "free"]["outside"]) for i in (2, 5)),
                  row["pair_mae"], k)
    print("E041 public table arithmetic OK")


if __name__ == "__main__":
    main()
