"""R230: one paired constraint after R229. Synthetic scenes, no camera files."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys

for prefix in ("OMP", "MKL", "OPENBLAS", "BLIS", "VECLIB_MAXIMUM", "NUMEXPR"):
    os.environ[prefix + "_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
SOURCE = {
    "R229/pairs.csv": "b00865c36dc605d22ba2c4a12bff3ded374e52393a037c03fda0b6c55254dd37",
    "R229/results.json": "4daa7b9f9783cbbbe47175500209a75d3f1f82bf2fb735077ef60c4659aa2966",
    "R229/lock_law.py": "b179a7823bde9b3d3af78a32feab657d9e03dfe4c810598be238f7b5b8243566",
    "R230/PLAN.md": "e9d12b2cf425786b7e4a581f3b79f5c99b4551cff708e5588f5d9a90b37b8be4",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def raw(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


for name, digest in SOURCE.items():
    check(sha256(raw(HERE.parent / name)).hexdigest() == digest, name)
sys.path.insert(0, str(HERE.parent / "R229"))
from lock_law import Locked, recount, NAMES, MATS, LAWS, SETS, INPUT
from fit import gates, TOL
import numpy as np
import scipy
from scipy.optimize import least_squares, minimize

LS = LAWS.index("LS")
MATERIALS = ("plain", "plus", "minus")
PHASES = "abj"
LIMIT = 0.8
MODES = {"locked": (3, 5, False), "dense": (5, 9, True)}


def prior_rows():
    data = list(csv.DictReader(StringIO(raw(HERE.parent / "R229/pairs.csv").decode())))
    expected = {(j, mat) for j in range(12) for mat in MATERIALS}
    paired = {}
    for run in MODES:
        old = [r for r in data if r["run"] == run]
        selected = [r for r in old if r["choice"] not in ("reject", "true")]
        check(len(old) == 48 and len(selected) == 36, "R229 selection")
        check({(int(r["j"]), r["material"]) for r in selected} == expected, "grid")
        for r in selected:
            check(r["choice"] == "up4" and not r["reason"], "prior gate")
            paired[run, int(r["j"]), r["material"]] = r
    return paired


def axial_fit(data, nodes):
    left, u, v, right = data
    check(np.array_equal(u[:, 0], u[:, 1]) and np.array_equal(v[:, 0], v[:, 1]), "LS")
    # Shift coordinates are measured along and across the baseline in metres.
    # Drop the fixed coordinate, do not use a zero-width bound or a penalty.
    offset = left - np.log(u[:, 1]) + np.log(v[:, 1])
    grid = np.linspace(-LIMIT, LIMIT, nodes)
    xy = np.column_stack((grid, np.zeros_like(grid)))
    initial = offset - right(xy[:, None, None, :])
    cache = [None, None]

    def both(d):
        t = float(d[0])
        if t != cache[0]:
            y, jac = right(np.array([t, 0.]), True)
            cache[:] = t, (offset - y, -jac[:, :1])
        return cache[1]

    result = []
    for sl in SETS:
        ii = np.argsort(np.std(initial[:, sl], axis=1), kind="stable")
        i0 = int(ii[0])
        # Exact index distance on the odd equally spaced grid.
        i1 = next(i for i in ii if 2 * abs(i-i0) >= nodes-1)

        def centered(d, col):
            y = both(d)[col][sl]
            return y - y.mean(axis=0)

        trials = []
        for i in (i0, i1):
            seed = np.array([grid[i]])
            for attempt, method in enumerate(("dogbox", "trf", "Powell")):
                if method == "Powell":
                    sol = minimize(lambda d: float(np.mean(centered(d, 0)**2)), seed,
                                   bounds=[(-LIMIT, LIMIT)], method=method,
                                   options=dict(xtol=1e-11, ftol=1e-13, maxiter=500))
                else:
                    sol = least_squares(lambda d: centered(d, 0), seed, jac=lambda d: centered(d, 1),
                                        bounds=(-LIMIT, LIMIT), method=method, ftol=1e-12,
                                        xtol=1e-12, gtol=1e-13, max_nfev=100 if not attempt else 500)
                if sol.success:
                    break
            else:
                raise RuntimeError(str(sol.message))
            d = float(sol.x[0])
            check(abs(d) <= LIMIT, "infeasible fit")
            y = both(sol.x)[0]
            beta = float(y[sl].mean())
            r = y - beta
            scores = [float(np.sqrt(np.mean(r[s]**2))) for s in (sl, *SETS[:2])]
            check(np.isfinite(scores).all(), "nonfinite score")
            trials.append(dict(rms=scores[0], x=[0., d, 0.], beta=beta, rec=scores[1:],
                               retries=attempt))
        best = min(t["rms"] for t in trials)
        keep = min((t for t in trials if t["rms"] <= best + TOL), key=lambda t: t["x"])
        keep["spread"] = max(t["rms"] for t in trials) - best
        keep["retries"] = sum(t["retries"] for t in trials)
        result.append(keep)
    return result


def one(run, j, material, prior):
    n, nodes, reverse = MODES[run]
    scene = Locked(j, (1, 3), "big", n)
    mat = MATS.index(material)
    ids = [2, 1, 3, 0, 4][::(-1 if reverse else 1)]
    fits = {NAMES[i]: axial_fit(scene.anonymous(i, mat, LS), nodes) for i in ids}
    stats = gates(list(fits.values()))
    stats["fits"] = fits
    stats["winners"] = [NAMES[ids[i]] for i in stats["winners"]]
    gate = stats["new"]
    ix = gate.pop("index")
    gate["choice"] = "reject" if ix is None else NAMES[ids[ix]]
    # Recompute the score and verdict from the original unlocked channels.
    rec, second, along = recount(stats, scene, mat, True)
    record = dict(run=run, j=j, material=material, choice=gate["choice"], reason=gate["reason"])
    detailed = []
    for k, phase in enumerate(PHASES):
        name = stats["winners"][k]
        record[phase+"_winner"] = name
        record[phase+"_d"] = fits[name][k]["x"][1]
        record[phase+"_second"] = second[k]
        for candidate, sols in fits.items():
            s = sols[k]
            check(s["x"][0] == s["x"][2] == 0., "unexpected free variable")
            reference = float(prior[phase+"_"+candidate])
            detailed.append(dict(**{key: record[key] for key in ("run", "j", "material")},
                                 candidate=candidate, phase=phase, d=s["x"][1], beta=s["beta"],
                                 rms=s["rms"], prior=reference, delta=s["rms"]-reference,
                                 rec_a=s["rec"][0], rec_b=s["rec"][1],
                                 spread=s["spread"], retries=s["retries"]))
    record.update(max_along=max(along), rec_a=rec[0], rec_b=rec[1],
                  max_ratio=max(rec[k] / second[k] for k in range(2)))
    return record, detailed


def csvdata(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for record in rows:
        writer.writerow({k: format(v, ".15g") if isinstance(v, float) else v
                         for k, v in record.items()})
    return stream.getvalue().encode("ascii")


def run_all():
    prior = prior_rows()
    records, detail, failures = [], [], []
    for (run, j, mat), old in sorted(prior.items()):
        try:
            row, rows = one(run, j, mat, old)
        except (RuntimeError, ArithmeticError) as error:
            failures.append(dict(run=run, j=j, material=mat, error=str(error)))
            continue
        records.append(row)
        detail.extend(rows)
    report = dict(inputs={**INPUT, **SOURCE}, numpy=np.__version__, scipy=scipy.__version__,
                  failures=failures, modes={})
    for run in MODES:
        part = [s for s in records if s["run"] == run]
        fits = [s for s in detail if s["run"] == run]
        failed = sum(t["run"] == run for t in failures)
        check(len(part)+failed == 36 and len(fits) == len(part)*15, "denominator")
        report["modes"][run] = dict(
            total=36, failures=failed, choices=Counter(r["choice"] for r in part),
            joint=Counter(r["j_winner"] for r in part),
            reasons=Counter(r["reason"] or "pass" for r in part),
            materials={m: Counter(r["choice"] for r in part if r["material"] == m)
                       for m in MATERIALS},
            retries=sum(t["retries"] for t in fits),
            worst_spread=max((t["spread"] for t in fits), default=None),
            min_delta=min((t["delta"] for t in fits), default=None),
            apparent_improvements=sum(t["delta"] < -5e-10 for t in fits))
    a, b = ({(v["j"], v["material"]): v for v in records if v["run"] == mode} for mode in MODES)
    report["paired"] = Counter(a[k]["choice"]+"/"+b[k]["choice"] for k in a.keys() & b.keys())
    report["ranking_changes"] = sum(any(a[k][p+"_winner"] != b[k][p+"_winner"]
                                        for p in PHASES) for k in a.keys() & b.keys())
    print(json.dumps(report["modes"], sort_keys=True))
    if not records:
        raise RuntimeError(str(failures))
    files = {"decisions.csv": csvdata(records), "fits.csv": csvdata(detail)}
    report["sha256"] = {k: sha256(v).hexdigest() for k, v in files.items()}
    files["summary.json"] = (json.dumps(report, sort_keys=True, indent=2,
                                      allow_nan=False)+"\n").encode()
    return files, failures


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true", help="publish new tables without overwriting")
    args = p.parse_args()
    results, failed = run_all()
    if args.create:
        check(not any((HERE / name).exists() for name in results), "refuse to overwrite")
    for name, blob in results.items():
        path = HERE / name
        if args.create:
            with path.open("xb") as out:
                out.write(blob)
        else:
            check(raw(path) == blob, "archive differs: "+name)
        print(name, sha256(blob).hexdigest())
    check(not failed, "failed fits, no verdict")
