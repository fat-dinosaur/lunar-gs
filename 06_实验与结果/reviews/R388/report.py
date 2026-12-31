"""Reproduce the tallies without running any estimator."""
import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
GATES = {"z": ("relz", .02), "g": ("dg", .15), "v": ("relv", .25),
         "match": ("match_px", .02)}


def summarize():
    with (HERE/"grid.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    find = {(r["case"], r["seed"], r["arm"]): r for r in rows}
    assert len(find) == len(rows) == 728

    def measurements(case, arm, column):
        return [float(r[column]) for r in rows if r["case"] == case
                and r["arm"] == arm and r[column] != ""]

    def tab(case, arm, columns):
        return " ".join(f"{median(measurements(case, arm, col)):.5g}"
                        if measurements(case, arm, col) else "-" for col in columns.split())

    def tally(batch, arm, gate):
        name, limit = GATES[gate]
        total = rejects = wrong = 0
        delta, fallback = [], []
        for row in rows:
            if row["case"] not in batch or row["arm"] != arm:
                continue
            total += 1
            take = row["take_"+gate] == "1"
            rejects += int(not take)
            if take:
                wrong += int(float(row[name]) >= limit)
            cheap = find[row["case"], row["seed"], "ewa"]
            if cheap[name]:
                base = float(cheap[name])
                fallback.append(base)
                delta.append(float(row[name]) if take else base)
        return (total-rejects-wrong, rejects, wrong, total,
                sum(delta)/len(delta) if delta else None,
                sum(fallback)/len(fallback) if fallback else None)

    print("case arm   rho0 drho mm relcov max_axis_error deg dg relv se_v chi match_px")
    cases = list(dict.fromkeys(r["case"] for r in rows))
    for case in cases:
        for arm in ("ewa", "thin", "point", "ray", "screen", "odd", "sr"):
            print(case, arm, tab(case, arm,
                  "rho0 drho center_mm relcov axes_rel short_deg dg relv se_v chi match_px"))
    print("case correct/reject/wrong on depth Z, tilt, conditional variance, matching slope")
    for case in cases:
        print(case, *(tally([case], "ray", gate)[:3] for gate in GATES))
    for batch in [cases[:10], cases[10:]]:
        print("gate success/reject/wrong/total, mean with fallback, mean EWA")
        for gate in GATES:
            print(gate, tally(batch, "ray", gate))
    print("case SR gates 1,2,3, pooled3, usable3, z>2.5, chi>2, maxChi>2, max back")
    for c in cases:
        print(c, *[int(sum(measurements(c, "sr", col))) for col in
                   ("gate1", "gate2", "gate3", "pooled3", "take_v")],
              *[sum(v > t for v in measurements(c, "sr", col)) for col, t in
                [("cross", 2.5), ("chi", 2.), ("worst_chi", 2.)]],
              max(measurements(c, "sr", "back"), default=None))
    print("failed", sum(bool(r["failed"]) for r in rows),
          "max reload", max(float(r["reload"]) for r in rows if r["reload"]))
    for method in ("ewa", "thin", "point", "ray", "screen", "odd", "sr"):
        selected = [r for r in rows if r["arm"] == method and not r["failed"]]
        print(method, "calls", sum(int(r["calls"]) for r in selected),
              "not converged", sum(int(r["ok"]) == 0 for r in selected))
    for c in ("W1", "N"):
        for arm in ("ray", "point", "sr"):
            print("bias", c, arm, tab(c, arm, "bias_v se_v center_mm sigma_z relstd"))
    for c in ("A", "B", "C", "D"):
        print(c, "point", tab(c, "point", "sigma_z relstd take_v take_z take_match"),
              "sr", tab(c, "sr", "sigma_z take_v"))


if __name__ == "__main__":
    summarize()
