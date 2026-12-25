"""由完整明细独立计算协议中的系数、收敛阶和失效标志。"""

import argparse
import csv
from itertools import groupby
from math import log2

from audit import BASE, SCALES, table


def read(name):
    with (BASE / name).open(encoding="utf-8") as f:
        return [{k: v if k in ("scene", "point", "mode", "case", "method", "part", "test4")
                 else float(v)
                 for k, v in row.items() if v != ""} for row in csv.DictReader(f)]


def groups(rows, keys):
    def ident(row):
        return tuple(row[k] for k in keys)
    for key, batch in groupby(sorted(rows, key=ident), key=ident):
        yield dict(zip(keys, key)), list(batch)


def order(a, b):
    return log2(abs(a / b)) if a and b else ""


def checks(main):
    for keys, batch in groups(main, ("scene", "point", "mode", "method")):
        assert tuple(row["sigma"] for row in batch) == SCALES
        a, b = batch[-2:]
        for part in ("", "D_"):
            out = dict(**keys, part="D" if part else "I")
            for ref in ("s", "0"):
                key = part + "e" + ref
                pred = b[part + "B" + ref]
                coef = b[key] / b["sigma"]**2
                rate = order(a[key], b[key])
                passed = abs(coef - pred) <= .03 * abs(pred) + 1e-5
                out.update({f"e03_{ref}": a[key], f"e015_{ref}": b[key],
                            f"order_{ref}": rate,
                            f"Bhat_{ref}": coef, f"B_{ref}": pred,
                            f"coef_ok_{ref}": int(passed)})
                if ref == "s":
                    near = min(abs(a[key]), abs(b[key])) <= 1.e-11
                    if keys["method"] in ("tilt", "mass"):
                        out["test4"] = ("near" if near else
                                        "pass" if 3.6 <= rate <= 4.4 else "fail")
                    if keys["method"] == "lap" and keys["scene"] != "affine_plane":
                        out["witness"] = int(bool(pred) and rate != ""
                                             and 1.8 <= rate <= 2.2 and passed)
            yield out


def display(main, stress, results):
    for keys, batch in groups(results, ("method", "part")):
        print(*keys.values(), len(batch),
              "coef fail s/0", *[sum(1 - r["coef_ok_" + ref] for r in batch)
                                for ref in ("s", "0")],
              "4 pass/near/fail", *[sum(r.get("test4") == v for r in batch)
                                     for v in ("pass", "near", "fail")],
              "witness", sum(r.get("witness", 0) for r in batch))
    for key in ("hit_px", "quad_delta", "D_quad_delta", "fd1_minus_D", "fd2_minus_D"):
        print(key, max(abs(r[key]) for r in main))
    for key in ("Cs_delta", "D_Cs_delta", "C0_delta", "D_C0_delta",
                "opt_delta", "D_opt_delta", "switch1", "switch2", "fd2_minus_D"):
        print("stress", key, max(abs(r[key]) for r in stress if key in r))
    pooled = [dict(r, group=r["case"].split("_")[0]) for r in stress]
    for keys, batch in groups(pooled, ("group", "method")):
        print(*keys.values(), len(batch), "worse", *[int(sum(r[k] for r in batch))
              for k in ("worse", "D_worse")], "max",
              *[f"{max(abs(r[k]) for r in batch):.3g}" for k in ("es", "D_es")])


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    main, stress = read("main.csv"), read("stress.csv")
    results = list(checks(main))
    display(main, stress, results)
    path = BASE / "checks.csv"
    if args.save:
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(table(results))
    elif table(results) != path.read_text(encoding="utf-8"):
        raise ValueError("checks.csv differs")


if __name__ == "__main__":
    run()
