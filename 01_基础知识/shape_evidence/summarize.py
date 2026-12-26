"""Tabulate only the fixed development replay CSV, no input handling for evaluation data."""
import csv
from fractions import Fraction as F
from pathlib import Path
from statistics import median

with Path(__file__).with_name("development.csv").open(encoding="utf8", newline="") as f:
    rows = list(csv.DictReader(f))
methods = tuple(dict.fromkeys(r["family"] for r in rows))
layers = ("a", "b", "weak", "null")
if len(rows) != 192 or len(methods) != 6:
    raise ValueError("missing rows")


def select(method, layers):
    return [r for r in rows if r["family"] == method and r["level"].split("_")[0] in layers]


def stats(r):
    cols = zip(*[(int(s["moved"]) > 0, int(s["sign"]) != 0, "x" in s["halves"], "y" in s["halves"],
                  s["centers"] == "1", F(s["ratio_bound"] or "0") >= F(1, 4), F(s["true_ratio"]) >= F(1, 4),
                  int(s["meets"]), F(s["center_gain_m"]) < 0, int(s["worse99"]) > 0,
                  int(s["moved"])*20 >= 1089, F(s["gain_m"]) >= F(1, 50),
                  F(s["pair_gain_m"]) >= F(1, 100)) for s in r])
    return [sum(col) for col in cols]


if __name__ == "__main__":
    print("method layer moved sign xhalf yhalf center certified actual joint harmedD harmed99 move5 height2 pair1",
          "mean_height_m mean_pair_m mean_center_m mean_99_m")
    for method in methods:
        for layer in (*layers, "strong"):
            r = select(method, ("a", "b") if layer == "strong" else (layer,))
            means = [float(sum(F(s[k]) for s in r)/len(r))
                     for k in ("gain_m", "pair_gain_m", "center_gain_m", "symmetric_gain_m")]
            print(method, layer, *stats(r), *(f"{v:.6f}" for v in means))
    for layer in layers:
        r = select("registered", (layer,))
        print(layer, "probe size<40, sign, side",
              sum(int(s["probe_width_256"]) < 160 for s in r),
              sum(int(s["probe_sign"]) != 0 for s in r),
              sum(int(s["probe_half"]) != 0 for s in r))
        for m in ("registered", "intervals"):
            subset = select(m, (layer,))
            print(m, layer, "keys/centers/ratio=min,median,max", *[
                tuple(round(float(v), 6) for v in (min(arr), median(arr), max(arr)))
                for arr in [[F(s[k]) for s in subset] for k in ("keys", "centers", "ratio_bound")]])
    reg = select("registered", layers)
    for m in ("marginal", "intervals"):
        compare = select(m, layers)
        for col in ("keys_sha256", "height_sha256"):
            print(m, col, "different", sum(x[col] != y[col] for x, y in zip(reg, compare)))
