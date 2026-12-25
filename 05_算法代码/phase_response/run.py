"""Predeclared development run. Write once with --record, otherwise recompute in memory."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from time import perf_counter, process_time

from design import (ANGLES, CASES, FORWARD, HERE, INITIAL, METHODS, OPPOSITE, PHASES, ROOT,
                    STEPS, WAVES, checksum, np, reference, require, scenes, slopes, solver, versions)
from fit import budgets, direct, trace
from measure import difference, pair, plane

FOLDER = HERE/"results"
SOURCES = ("PROTOCOL.md", "budget.json", "design.py", "fit.py", "measure.py", "run.py")
EXTRA = (*PHASES, "detach")
COUNTS = {"physical": 96, "pairs": 864, "planes": 528, "layer": 48,
          "progress": 64, "timing": 96}


def pins():
    solver.verify()
    dependencies = [ROOT/solver.LOCK["generator"], *(solver.HERE/f for f in
                    ("__init__.py", "metrics.py", "solver.py", "sources.json")),
                    *(ROOT/f for f in solver.LOCK["sha256_lf"])]
    return {p.relative_to(ROOT).as_posix(): checksum(p.read_bytes())
            for p in [*(HERE/f for f in SOURCES), *dependencies]}


def as_csv(rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(row.keys() == rows[0].keys(), "incomplete row")
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                         for k, v in row.items()})
    return output.getvalue().encode()


def as_json(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def fits(images, sl, case):
    """Only experimental design selects methods. Each individual solver is image-only."""
    results, count = {}, 0
    for name in INITIAL if case == "base" else ("zero",):
        methods = METHODS if name == "zero" else FORWARD
        if name == "zero" and case == "base":
            methods = (*methods, *EXTRA)
        for side, image in images.items():
            control = None
            for m in methods:
                result = direct(image, INITIAL[name], sl, m, control=control)
                results[name, m, side] = result
                count += 1
                if control is None:
                    control = result
    return results, count


def main_controls(images, sl, full, tag, steps, tables):
    count, predictions = 0, {}
    zero = INITIAL["zero"]
    for side in ("pit", "hill", "flat"):
        image = images[side]
        fixed = {m: full["zero", m, side] for m in (*METHODS, *EXTRA)}
        z = {m: fit["height_m"] for m, fit in fixed.items()}
        d = lambda left, right: difference(z[left], z[right])
        fractional = d("early", "late")
        integer = d("gs", "integer")
        tables["layer"].append(dict(**tag, side=side, early_late_m=fractional,
                                    early_gs_m=d("early", "gs"), late_gs_m=d("late", "gs"),
                                    integer_m=integer,
                                    resolved=int(fractional > max(.0001, 10.*integer))))
        if side == "flat":
            continue
        # -gs(Y, -s) reverses optical order under z -> -z. Compare against -gs(swap(Y), s).
        reverse_check = None
        if tag["j"] == 1:
            opposite = "hill" if side == "pit" else "pit"
            reversed_slopes = direct(image, zero, -sl, "gs")
            reverse_check = difference(-reversed_slopes["height_m"],
                                       -full["zero", "gs", opposite]["height_m"])
            require(reverse_check <= 1.e-5, "reversal differs from image swap")
            count += 1
        for m in FORWARD:
            saved = trace(image, zero, sl, m, fixed[m])
            count += 1
            tables["progress"].append(dict(**tag, side=side, method=m,
                                           from160_m=difference(saved[160], saved[320]),
                                           from319_m=difference(saved[319], saved[320]),
                                           reversed_rms_m=reverse_check if m == "gs" else None))
            for t in STEPS:
                if t != 40:
                    predictions[m, t, "trace", side] = saved[t]
        # Independent timing calls. Rotate the order to avoid a fixed leading method.
        order = (tag["j"]+(tag["angle"] != 0)+(side == "hill")) % len(METHODS)
        for m in METHODS[order:]+METHODS[:order]:
            calibrated = direct(image, zero, sl, m, steps[m], control=fixed["gs"])
            count += 1
            if m == "gs":
                require(np.array_equal(calibrated["height_m"], z[m]), "repeat changed")
            else:
                predictions[m, steps[m], "cpu", side] = calibrated["height_m"]
            tables["timing"].append(dict(**tag, side=side, method=m, steps=steps[m],
                                         cpu_s=calibrated["cpu_s"]))
    return predictions, count


def block(j, angle, case, steps, tables):
    tag = dict(j=j, angle=angle)
    images, physical = scenes(j, angle, case)
    physical.setdefault("flat_high_sha256", None)
    tables["physical"].append(dict(**tag, case=case, **physical))
    sl = slopes(angle)
    full, count = fits(images, sl, case)
    extra = {}
    if case == "base":
        extra, n = main_controls(images, sl, full, tag, steps, tables)
        count += n
    # Evaluation starts only after all image-only solves for this block.
    truth, level = reference(case)
    z = {k: fit["height_m"] for k, fit in full.items()}

    def add(p, u, method, mode, init="zero", other="zero", t=40, flat=None):
        row = pair(p, u, truth, flat)
        tables["pairs"].append(dict(**tag, case=case, method=method, mode=mode,
                                    init=init, hill_init=other, steps=t, **row))

    for (name, method, side), p in z.items():
        if side.startswith("flat"):
            target = -level if side == "flat" else level
            tables["planes"].append(dict(**tag, case=case, init=name, method=method,
                                         level_m=target, **plane(p, target)))
        if side != "pit":
            continue
        if case == "null":
            require(np.array_equal(p, z[name, method, "hill"]) and
                    np.array_equal(p, z[name, method, "flat"]), "same input different prediction")
        for other in ([name] if name == "zero" else [name, OPPOSITE[name]]):
            u = z[other, method, "hill"]
            flat2 = "flat_high" if case == "offset" else "flat"
            avg_flat = .5*(z[name, method, "flat"]+z[other, method, flat2])
            add(p, u, method, "same" if other == name else "mirror", name, other, flat=avg_flat)
        if case == "base" and name == "zero" and method == "gs":
            add(-u, -p, "reverse", "order", flat=-avg_flat)
            odd = .5*(u-p)
            add(-odd, odd, "odd", "two_fits", t=80, flat=np.zeros_like(p))
    for (method, t, mode, side), p in extra.items():
        if side == "pit":
            add(p, extra[method, t, mode, "hill"], method, mode, t=t)
    return count


def run():
    start, cpu = perf_counter(), process_time()
    steps = budgets()
    sources = pins()
    tables = {k: [] for k in COUNTS}
    fits_n = 0
    for j in WAVES:
        for angle in ANGLES:
            for case in CASES:
                fits_n += block(j, angle, case, steps, tables)
            print("j", j, "angle", angle, "solves", fits_n, "counts",
                  [len(x) for x in tables.values()], "elapsed", round(perf_counter()-start), flush=True)
    require(fits_n == 1652, "wrong fit count")
    require({k: len(v) for k, v in tables.items()} == COUNTS, "wrong result count")
    require(sources == pins(), "source changed while running")
    timings = as_csv(tables.pop("timing"))
    output = {k+".csv": as_csv(v) for k, v in tables.items()}
    manifest = dict(versions=versions(), sources_lf_sha256=sources, solves=fits_n,
                    counts=COUNTS, steps=steps, tables_lf_sha256={k:checksum(v) for k,v in output.items()})
    output["manifest.json"] = as_json(manifest)
    timing = dict(wall_s=perf_counter()-start, cpu_s=process_time()-cpu,
                  timing_lf_sha256=checksum(timings))
    return output, timings, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    require(args.record != FOLDER.exists(), "recording requires a fresh results directory")
    output, timings, timing = run()
    print("science root", checksum(output["manifest.json"]), timing)
    if args.record:
        FOLDER.mkdir()
        output["timing.csv"] = timings
        output["time.json"] = as_json(timing)
    for name, raw in output.items():
        path = FOLDER/name
        if args.record:
            with path.open("xb") as stream:
                stream.write(raw)
        else:
            require(path.read_bytes().replace(b"\r\n", b"\n") == raw, "different "+name)
    print("recorded" if args.record else "matched all scientific tables")


if __name__ == "__main__":
    main()
