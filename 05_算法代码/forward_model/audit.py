"""Verify case coverage and summarize the locked comparisons in PROTOCOL.md."""
import csv
from itertools import combinations, product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
METHODS = ("unit", "map", "area", "segment", "no_box", "wide")
CASES = tuple(product(("plane", "wave"), range(4), (0., 0.008), ("uniform", "irregular", "fine")))


def read_profiles():
    rows = {}
    with (ROOT / "profiles.csv").open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            key = (row.pop("mode"), int(row.pop("phase")), float(row.pop("noise_sd")),
                   row.pop("grid"), row.pop("method"))
            assert key not in rows
            values = {k: float(v) for k, v in row.items()}
            assert all(map(isfinite, values.values()))
            assert isclose(values["estimate_m"]-values["bias_m"], 0.36, abs_tol=1.e-10)
            assert -0.25 <= values["estimate_m"] <= 0.75
            assert values["derivative_norm"] > 0 and values["rmse"] >= 0
            rows[key] = values
    assert set(rows) == {(*key, name) for key in CASES for name in METHODS}
    return rows


def summarize(rows):
    print("Mean absolute error (m) and mean RMSE by method:", *METHODS)
    for terrain, noise, grid in product(("plane", "wave"), (0., 0.008),
                                        ("uniform", "irregular", "fine")):
        values = [[rows[terrain, i, noise, grid, m] for i in range(4)] for m in METHODS]
        for col in ("bias_m", "rmse"):
            scores = [mean(abs(r[col]) for r in group) for group in values]
            print(terrain, noise, grid, col, *(f"{v:.7f}" for v in scores))

    nontrivial = [v for k, v in rows.items() if k[2] == 0 and abs(v["bias_m"]) > 1.e-4]
    matched = sum(v["bias_m"]*v["first_order_m"] > 0 for v in nontrivial)
    print("First-order direction hits", matched, "/", len(nontrivial))

    reverse = []
    for key in CASES:
        for m, n in combinations(METHODS, 2):
            a, b = rows[*key, m], rows[*key, n]
            if b["rmse"] < a["rmse"]:
                a, b, m, n = b, a, n, m
            gap = abs(a["bias_m"])-abs(b["bias_m"])
            if b["rmse"]-a["rmse"] >= 1.e-6 and gap >= 1.e-4:
                reverse.append((gap, key, m, n))
    print("Rank reversals", len(reverse), "/", len(CASES)*15)
    print("Noise-free reversals", sum(pair[1][2] == 0 for pair in reverse))
    print("Largest noiseless gap", max(r for r in reverse if r[1][2] == 0))
    print("Largest gap", max(reverse))
    print("Plane map vs area estimates, max abs difference", max(
        abs(rows[*k, "map"]["estimate_m"] - rows[*k, "area"]["estimate_m"])
        for k in CASES if k[0] == "plane"))


def verify_edges():
    records = {}
    with (ROOT / "edges.csv").open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            key = (float(row.pop("thickness")), row.pop("method"))
            assert key not in records
            records[key] = {k: float(v) for k, v in row.items()}
    assert set(records) == set(product((1., 4., 10.), ("ray", "post", "density")))
    for tau in (1., 4., 10.):
        assert abs(records[tau, "ray"]["x_bias_m"]) < 1.e-7
        assert abs(records[tau, "ray"]["z_bias_m"]) < 1.e-7
        print("thickness", tau, "post and density z bias (m)",
              records[tau, "post"]["z_bias_m"], records[tau, "density"]["z_bias_m"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O to check all assertions")
    summarize(read_profiles())
    verify_edges()
