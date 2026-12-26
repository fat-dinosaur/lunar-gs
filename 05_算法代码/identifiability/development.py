"""Offline development only, fixed artificial source and one approved seed."""
from argparse import ArgumentParser
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from types import ModuleType

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import scipy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from identifiability.metrics import INIT_MODES, Region, measure_pair, rms
from identifiability.phase import contrast, probe
from identifiability.solver import BASE, HERE, LOCK, ROOT, checksum, require, verify

SEED = 1701
KINDS = ("null", "weak", "pit")
ANGLES = (0., 37., 90.)


def generator():
    path = BASE/LOCK["generator"]
    # A merged version is allowed only if it matches the preregistered bytes.
    if path.is_file() and checksum(path.read_bytes()) == LOCK["generator_sha256_lf"]:
        src = path.read_bytes()
    else:
        ref = LOCK["generator_commit"]+":"+LOCK["generator"]
        src = subprocess.check_output(["git", "show", ref], cwd=ROOT)
    require(checksum(src) == LOCK["generator_sha256_lf"], "changed generator")
    mod = ModuleType("_e010_development_source")
    mod.__file__ = str(path)
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def text_json(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def table(rows):
    f = StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def pins():
    names = ("PROTOCOL.md", "sources.json", "__init__.py", "solver.py", "metrics.py",
             "phase.py", "development.py")
    return {k: checksum((HERE/k).read_bytes()) for k in names}


def run():
    codes = pins()
    verify()
    require(torch.get_num_threads() == 1, "expected one CPU thread")
    gen = generator()
    phase = dict(probe=probe())
    start = perf_counter()
    metrics, pairs, sensitivities, sources, times = [], [], [], [], []
    for kind in KINDS:
        for angle in ANGLES:
            tag = dict(kind=kind, angle_deg=angle)
            plane, pit = gen.pair(seed=SEED, angle=angle, kind=kind)
            dc = pit["image"]-plane["image"]
            derivative = max(float(abs(x["dimage_drelief"]).max()) for x in (plane, pit))
            if kind == "null":
                require(not np.any(dc) and derivative == 0., "strict equality broken")
            else:
                require(rms(dc) > 0., "missing physical signal")
            sources.append(dict(**tag, image_change_rms=rms(dc), derivative_max=derivative,
                                hit_max_m=max(x["max_hit_residual_m"] for x in (plane, pit))))
            estimates = {}
            for init in INIT_MODES:
                rows, matched, z = measure_pair(plane, pit, init_mode=init)
                for row in rows:
                    t = row.pop("seconds")
                    if t is not None:
                        times.append(dict(**tag, init=init, method=row["method"], side=row["side"],
                                          solver_s=round(t, 7)))
                    metrics.append(dict(**tag, **row))
                pairs.extend(dict(**tag, **x) for x in matched)
                estimates[init] = z
            if kind == "null" and angle == 0.:
                phase["plane"] = contrast(plane, estimates["zero"]["gs"][0])
            region = Region(len(plane["height_m"]), plane["spacing_m"])
            for k in estimates["zero"]:
                for j, side in enumerate(("plane", "pit")):
                    a = estimates["plus"][k][j]
                    b = estimates["minus"][k][j]
                    sensitivities.append(dict(**tag, method=k, side=side,
                                              half_span_rms_m=.5*rms((a-b)[region.center])))
            print(kind, angle, len(times), round(perf_counter()-start, 2), flush=True)
    require(len(times) == 234 and len(pairs) == 171 and len(metrics) == 342, "wrong denominator")
    verify()
    require(pins() == codes, "code changed during computation")
    output = {"cases.csv": table(metrics), "pairs.csv": table(pairs),
              "signed_initial.csv": table(sensitivities), "physical.csv": table(sources),
              "phase.json": text_json(phase)}
    record = dict(seed=SEED, kinds=KINDS, angles_deg=ANGLES, methods_fit=len(times),
                  phase_extra_fits=3, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
                  sources_sha256_lf=codes, tables_sha256_lf={k:checksum(v) for k, v in output.items()})
    output["development.json"] = text_json(record)
    return output, times, perf_counter()-start


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    options = parser.parse_args()
    folder = HERE/"dev1701"
    if options.record and folder.exists():
        raise FileExistsError("saved record exists")
    output, times, total = run()
    if options.record:
        folder.mkdir()
        output["timing.csv"] = table(times)
        output["wall_seconds.txt"] = (f"{total:.3f}\n").encode()
    for name, raw in output.items():
        path = folder/name
        if options.record:
            with path.open("xb") as f:
                f.write(raw)
        else:
            require(path.read_bytes().replace(b"\r\n", b"\n") == raw, "replay mismatch "+name)
    print("development sha256", hashlib.sha256(output["development.json"]).hexdigest(),
          "seconds", round(total, 3))


if __name__ == "__main__":
    main()
