"""Run one registered split. Selection uses only completion clocks, never ground truth."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import time
from framework import HERE, LOCK, PLAN, Trial, np, torch
from family import Family, GSD, X, Y, metrics
from test_controls import warmup


def table(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, [*rows[0]], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(float(v), 10) if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return buffer.getvalue().encode()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def trial_order(seed, index):
    pairs = [(k, color) for k in PLAN["methods"] for color in PLAN["material"]]
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 771]))
    return [pairs[j] for j in rng.permutation(len(pairs))]


def check_release():
    # The mini set may only run from committed, locked code.
    name = "lock.json"
    expected = subprocess.check_output(["git", "show", "HEAD:./"+name], cwd=HERE)
    if (HERE/name).read_bytes() != expected:
        raise ValueError("uncommitted lock")
    for file, sha in json.loads(expected)["files"].items():
        code = subprocess.check_output(["git", "show", "HEAD:./"+file], cwd=HERE)
        if code != (HERE/file).read_bytes() or hashlib.sha256(code).hexdigest() != sha:
            raise ValueError("changed registered file: "+file)


def run(split, replay):
    if split == "mini":
        check_release()
    if replay:
        frozen = {}
        with (HERE/(split+"_clock.csv")).open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                frozen[(row["case"], row["method"], row["material"])] = int(row["selected"])
    start = time.process_time()
    t0 = time.perf_counter()
    init = Trial(warmup())
    for method in PLAN["methods"]:
        init.run(method, "learn", 5)
    records, clocks, starts = [], [], []
    for seed in PLAN["scenes"][split]:
        family = Family(seed)
        index = 0
        for rough in PLAN["scenes"]["roughness"]:
            for shape in PLAN["scenes"]["shape"]:
                frames, margin = family.photos(rough, shape)
                for phase, images in frames.items():
                    case = f"{seed}-{rough}-{shape}-{phase}"
                    header = dict(case=case, seed=seed, rough=rough, shape=shape, phase=phase)
                    t = time.perf_counter_ns()
                    scene = Trial(images)
                    init_ns = time.perf_counter_ns()-t
                    initial = scene.z0.numpy().copy()*GSD
                    h0 = digest(initial)
                    c0 = digest(scene.c0.numpy())
                    predictions = {}
                    for method, material in trial_order(seed, index):
                        if time.process_time()-start > 700:
                            raise RuntimeError("single split CPU guard")
                        predictions[method, material] = scene.run(method, material)
                        if digest(scene.z0.numpy()*GSD) != h0 or digest(scene.c0.numpy()) != c0:
                            raise ValueError("initial arrays mutated")
                    index += 1
                    # Identical clock allowance for all 12 arms, inclusive of every checkpoint copy.
                    budget = min(int(v[1][-1]) for v in predictions.values())
                    stages = []
                    for order, ((method, material), (out, times, cpu)) in enumerate(predictions.items()):
                        k = int(np.searchsorted(times, budget, side="right"))
                        if replay:
                            k = frozen[case, method, material]
                        clocks.append(dict(case=case, order=order, method=method, material=material,
                            init_ns=init_ns, budget_ns=budget, selected=k,
                            completed_ns=int(times[k-1]) if k else 0,
                            next_ns=int(times[k]) if k < 100 else 0,
                            total_ns=int(times[-1]), process_ns=cpu))
                        for read, step in (("equal", k), ("s25", 25), ("s100", 100)):
                            stages.append((method, material, read, step, out[step] if step else initial))
                    # Evaluation begins after fixing the readout indices.
                    truth = family.terrain(X, Y, rough, shape)
                    starts.append(dict(**header, images=digest(images), z0=h0, gray0=c0, truth=digest(truth),
                                       min_du_dx=margin, **metrics(initial, truth, family.rho)))
                    for method, material, read, step, z in stages:
                        records.append(dict(**header, method=method, material=material, read=read,
                                            step=step, sha256=digest(z), **metrics(z, truth, family.rho)))
                    print(case, "budget_ms", round(budget/1e6, 1),
                          "cpu_s", round(time.process_time()-start, 1), flush=True)
    files = {"cases": table(starts), "scores": table(records)}
    if not replay:
        files["clock"] = table(clocks)
    print("split", split, "replay", replay, "wall_s", round(time.perf_counter()-t0, 2),
          "process_s", round(time.process_time()-start, 2), flush=True)
    for name, data in files.items():
        path = HERE/(split+"_"+name+".csv")
        if replay:
            if data != path.read_bytes():
                raise ValueError("replay mismatch "+name)
        else:
            with path.open("xb") as file:
                file.write(data)
        print(name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "mini"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.split, args.replay)
