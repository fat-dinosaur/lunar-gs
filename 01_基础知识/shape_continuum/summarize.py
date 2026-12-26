"""Summarize the fixed CSV only. Count unsupported variant rows outside every denominator."""
import csv
from fractions import Fraction as F
from pathlib import Path

with Path(__file__).with_name("development.csv").open(encoding="utf8", newline="") as f:
    data = list(csv.DictReader(f))

if len(data) != 308:
    raise ValueError("incomplete replay")
second = Path(__file__).with_name("additional.csv")
if second.is_file():
    with second.open(encoding="utf8", newline="") as f:
        data.extend(csv.DictReader(f))
    if len(data) != 440:
        raise ValueError("incomplete supplement")
print("method layer valid moved sign fixedXY directionQuarter guaranteedQuarter joint",
      "centerWorse any99Worse meanHeight_m meanEdge_m meanD_m minBound minActual centersRange")
for method in dict.fromkeys(d["family"] for d in data):
    rows = [d for d in data if d["family"] == method]
    strong = [d for d in rows if d["level"].split("_")[0] in ("a", "b")]
    passed = [g for g in "0123" if sum(int(d["joint"]) for d in strong if d["group"] == g) == 4]
    for label in ("a", "b", "strong", "weak", "null", "stripe", "flat"):
        batch = strong if label == "strong" else [d for d in rows if d["level"].split("_")[0] == label]
        r = [d for d in batch if d["status"] == "valid"]
        if not r:
            print(method, label, "no applicable case")
            continue
        checks = [(int(d["moved"]) > 0, int(d["sign"]) != 0, d["centers"] == "1",
                   F(d["true_ratio"]) >= F(1, 4), F(d["ratio_bound"] or "0") >= F(1, 4),
                   int(d["joint"]), F(d["center_m"]) < 0, int(d["worse99"]) > 0) for d in r]
        means = [sum(F(d[k]) for d in r)/len(r) for k in ("height_m", "edge_m", "center_m")]
        bounds = [F(d["ratio_bound"]) for d in r if d["ratio_bound"]]
        centers = [int(d["centers"]) for d in r if d["centers"]]
        print(method, label, len(r), *map(sum, zip(*checks)), *(f"{float(x):.6f}" for x in means),
              min(bounds, default="-"), min(F(d["true_ratio"]) for d in r),
              (min(centers), max(centers)) if centers else "-")
    print(method, "groups", passed, "outside", sum(d["status"] != "valid" for d in rows))
