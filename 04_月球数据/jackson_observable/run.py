"""Rebuild the tables and plots with the pinned public sources; no prediction or observation files."""
from layout import (HERE, PLAN, REV, SPECS, ALLOWED, sha, public, load, check, np, footprints, direction,
                    colocation)
import csv
import json
import sys
from time import perf_counter

from threadpoolctl import threadpool_info
import waves


def scalar(x):
    return x.item() if isinstance(x, np.generic) else x


def put(name, data):
    with (HERE/name).open("w", encoding="utf-8", newline="") as f:
        if name.endswith(".json"):
            json.dump(data, f, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False, default=scalar)
            f.write("\n")
        else:
            writer = csv.DictWriter(f, list(data[0]), lineterminator="\n")
            writer.writeheader()
            fmt = ".17g" if name.endswith("coefficients.csv") else ".12g"
            for row in data:
                if name == "polar.csv" and row["angle_deg"] % 1:
                    continue  # Plot export at 1 degree. All calculations use 0.5 degree steps.
                writer.writerow({k: format(v, fmt) if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})


def main():
    check(sha((HERE/"PLAN.md").read_bytes()) == PLAN, "changed plan")
    check(all(t["num_threads"] == 1 for t in threadpool_info()), "single thread")
    check(sys.argv[1:] in ([], ["--spectra"], ["--packet"]), "unexpected argument")
    tasks = ("spectra", "packet") if not sys.argv[1:] else (sys.argv[1][2:],)
    start = perf_counter()
    out = {k: [] for k in ("directions", "neighborhoods", "spectra", "polar", "local", "mass",
                           "packet", "coefficients", "singular")}
    geometry, nulls = {}, {}
    for study in SPECS:
        g = load(study)
        fp = footprints(g.xy)
        if "spectra" in tasks:
            out["directions"].extend(direction(g))
            geo, rows = colocation(g)
            out["neighborhoods"].extend(rows)
            *tables, diagnostic = waves.run(g, fp)
            for field, data in zip(("spectra", "polar", "local", "mass"), tables, strict=True):
                out[field].extend(data)
            geometry[study] = dict(**geo, **diagnostic, counts=g.counts, same_endpoints=len(g.used),
                                   max_reprojection_m=g.max_reprojection_m)
        if "packet" in tasks:
            from packet import experiment
            rows, coeffs, spectrum, nulls[study] = experiment(g, fp)
            out["packet"].extend(rows)
            out["coefficients"].extend(coeffs)
            out["singular"].extend(spectrum)
        print("completed", study, round(perf_counter()-start, 2), "s", flush=True)
    for key, rows in out.items():
        if rows:
            put(key+".csv", rows)
    if geometry:
        put("geometry.json", dict(geometry=geometry, snapshot=REV, plan_sha256=PLAN,
                                 inputs={k: sha(public(k)) for k in ALLOWED}))
    if nulls:
        put("witness.json", nulls)
    if not sys.argv[1:]:
        from continuous import extend
        import deletion
        import interior
        extend()
        deletion.extra()
        interior.extra()
        from chart import draw
        draw()


if __name__ == "__main__":
    main()
