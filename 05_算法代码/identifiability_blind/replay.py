"""Open only after complete E010 prediction verification. Reuse fits, never optimize."""
from argparse import ArgumentParser
import csv
from io import StringIO
import os
from pathlib import Path
from types import FunctionType

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

import archive as a
from identifiability import metrics as m

TABLES_PER_SEED = dict(cases=342, pairs=171, signed_initial=114, physical=9,
                       phase_cases=24, phase_pairs=12, phase_contrasts=6)
PHASES = (.125, .5, .875, 1.5)
KINDS = ("null", "weak", "pit")


def cached(solutions, angle, init, method, phase=.5):
    i = a.order(angle).index((init, method, phase))
    return dict(method=method, seconds=None, **{k: solutions[k][i] for k in a.OUTPUTS})


def measure(scenes, solutions, angle, init):
    """Private binding of the unmodified paired metric routine, with no solver fallback."""
    expected = [(k, j) for k in (a.METHODS if angle == 0 else a.METHODS[:-1]) for j in (0, 1)]
    calls = iter(expected)

    def fetch(image, initial_z, slope, spacing_m, *, method, offset_px, steps):
        k, j = next(calls)
        a.expect(method == k and steps == 40 and image is scenes[j]["image"] and
                 spacing_m == a.GSD and np.array_equal(slope, scenes[j]["slope"]) and
                 np.array_equal(offset_px, np.zeros((2, 2))) and
                 np.array_equal(initial_z, m.initial(a.N, a.GSD, init)), "uncached fit request")
        return cached(solutions[j], angle, init, k)

    fn = m.measure_pair
    evaluate = FunctionType(fn.__code__, {**fn.__globals__, "solve": fetch}, fn.__name__,
                            fn.__defaults__, fn.__closure__)
    result = evaluate(*scenes, init_mode=init, steps=40)
    a.expect(next(calls, None) is None, "unused saved prediction")
    return result


def phase_tables(tag, scenes, arrays, region, targets):
    init = m.initial(a.N, a.GSD, "zero")
    truth = scenes[1]["height_m"]-scenes[0]["height_m"]
    outputs = {}
    equal = np.array_equal(scenes[0]["image"], scenes[1]["image"])
    for p in PHASES:
        sides, z = [], []
        labels = dict(**tag, method="gs", init="zero", phase=p, equal_images=equal)
        for j, side in enumerate(("plane", "pit")):
            fit = cached(arrays[j], 0, "zero", "gs", p)
            z.append(fit["height_m"])
            row = m.evaluate(scenes[j], z[j], init, region, fit)
            row.pop("seconds")
            sides.append(row)
            targets["phase_cases"].append(dict(**labels, side=side, **row))
        outputs[p] = z
        diff = m.compare(truth, z[1]-z[0], *sides, region)
        targets["phase_pairs"].append(dict(**labels, **diff))
    for j, side in enumerate(("plane", "pit")):
        def distance(x, y):
            return m.rms((outputs[x][j]-outputs[y][j])[region.center])
        baseline = distance(.5, 1.5)
        first, second, full = distance(.125, .5), distance(.5, .875), distance(.125, .875)
        largest = max(first, second, full)
        targets["phase_contrasts"].append(dict(**tag, method="gs", init="zero", side=side,
            integer_shift_rms_m=baseline, rms_125_500_m=first, rms_500_875_m=second,
            rms_125_875_m=full, max_noninteger_rms_m=largest,
            distinguishable=largest > max(1.e-5, 10.*baseline)))


def score_group(group, solutions, targets):
    tag = dict(seed=group["seed"], angle_deg=group["angle"], kind=group["kind"],
               flat_id=group["flat_id"], pit_id=group["pit_id"])
    scenes = (group["flat"], group["pit"])
    angle = group["angle"]
    image_delta = scenes[1]["image"]-scenes[0]["image"]
    derivative = max(float(abs(x["dimage_drelief"]).max()) for x in scenes)
    a.expect((group["kind"] == "null") == (not np.any(image_delta)) == (derivative == 0.),
             "physical control changed")
    targets["physical"].append(dict(**tag, image_change_rms=m.rms(image_delta),
                                    derivative_max=derivative,
                                    hit_max_m=max(x["max_hit_residual_m"] for x in scenes)))
    estimates = {}
    for init in a.INIT:
        rows, paired, estimates[init] = measure(scenes, solutions, angle, init)
        for row in rows:
            row.pop("seconds")
            targets["cases"].append(dict(**tag, **row))
        targets["pairs"].extend(dict(**tag, **r) for r in paired)
    region = m.Region(a.N, a.GSD)
    for k in estimates["zero"]:
        for j, side in enumerate(("plane", "pit")):
            z = estimates["plus"][k][j]-estimates["minus"][k][j]
            targets["signed_initial"].append(dict(**tag, method=k, side=side,
                                                  half_span_rms_m=.5*m.rms(z[region.center])))
    if angle == 0:
        phase_tables(tag, scenes, solutions, region, targets)


def collect(root, folder, header, pairs):
    job = header["job"]
    mode = job["mode"]
    metadata = a.index(root, mode, job["input_sha256"], exported=False)
    signatures = {c["key"]: c["receipt_sha256"] for c in header["cases"]}
    used, groups = set(), set()
    tables = {k: [] for k in TABLES_PER_SEED}
    for pair in pairs:
        group = (pair["seed"], pair["angle"], pair["kind"])
        a.expect(group not in groups and group[1] in (0, 37, 90) and group[2] in KINDS,
                 "duplicate or unexpected physical group")
        groups.add(group)
        solutions = []
        for side in ("flat", "pit"):
            key = pair[side+"_id"]
            a.expect(key in signatures and key not in used, "repeated or unknown ID")
            used.add(key)
            scene = pair[side]
            identity = a.identity(dict(image=scene["image"], slopes=scene["slope"],
                                       spacing_m=np.asarray(scene["spacing_m"])))
            a.expect(identity["angle_deg"] == pair["angle"], "orientation mismatch")
            expected = a.binding(job, key, metadata[key], identity)
            _, data = a.load(folder/key, job, key, signatures[key], reference=expected)
            solutions.append(data)
        score_group(pair, solutions, tables)
    n = 1 if mode == "demo" else 96
    seeds = {g[0] for g in groups}
    a.expect(len(seeds) == n and len(groups) == n*9 and used == set(signatures),
             "groups or input denominator changed")
    for name, expected in TABLES_PER_SEED.items():
        a.expect(len(tables[name]) == n*expected, "incomplete report "+name)
    return tables, n


def csv_bytes(rows):
    buf = StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def replay(package, commitment, root, out, *, demo=False):
    mode = "demo" if demo else "formal"
    package, path = a.clean(package), a.clean(commitment)
    a.separate(package, path)
    signature = a.commitment(path)
    header, _ = a.verified(package, mode, signature)
    # Only now access the release directory or import its public reconstruction code.
    originals, report = a.clean(root), a.clean(out)
    a.separate(package, path, originals, report)
    a.expect(not report.exists(), "existing report")
    a.read_file(originals/"input.json", 8_000_000, header["job"]["input_sha256"])
    from source import source
    with source() as module:
        pairs = module.iter_pairs(originals, demo=demo)
        tables, seeds = collect(originals, package/"cases", header, pairs)
    summary = dict(schema=a.SCHEMA, mode=mode, prediction_sha256=signature,
                   input_sha256=header["job"]["input_sha256"], seeds=seeds,
                   groups=9*seeds, counts={k: len(v) for k, v in tables.items()},
                   runtime=a.environment(), table_sha256={},
                   replay_sha256_lf={f: a.sha((a.HERE/f).read_bytes().replace(b"\r\n", b"\n"))
                                     for f in ("replay.py", "source.py")})
    report.mkdir(parents=True)
    for name, rows in tables.items():
        file = name+".csv"
        summary["table_sha256"][file] = a.persist(report/file, csv_bytes(rows))
    return a.persist(report/"summary.json", a.encoded(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("package", "commitment", "root", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--demo", action="store_true")
    print(replay(**vars(parser.parse_args())))
