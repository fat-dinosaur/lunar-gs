"""R381. New artificial inputs; original numbers remain frozen in results.json."""

import csv
from pathlib import Path
import runpy
import sys
import time
import tracemalloc

import numpy as np

HERE = Path(__file__).parent
base = runpy.run_path(str(HERE/"trial.py"))
ac, rig = base["ac"], base["RIG"]
experiments = (*base["CASES"], "A", "B", "C", "D", "E", "B1", "B1n", "B2")
methods = ("keep", "independent", "all", "flat", "staged", "all2", "flat2", "staged2")


def geometry(name, target):
    if name in base["CASES"]:
        return base["fixture"](name, target)
    if name in ("A", "B", "C"):
        data = np.array([[16.25, 6.25, 1.30, 1.20, .88, .92], [14.5, 4.75, 1.25, 1.4, .81, .5],
                         [12.25, 2.75, 1.5, 1.5, .78, .3], [3, 2.25, .95, .95, .85, .7]])
        if not target:
            if name == "A":
                data[:3, 1] = [7.5, 6., 4.]
            elif name == "B":
                data[:2, 1] = [5., 6.]
            else:
                data[2, 2:4] = [1.05, 2.05]
    elif name in ("D", "E"):
        data = np.array([[11.25, 4, 1.35, 1.35, .82, .65], [13.75, 6, 1.35, 1.35, .82, .65]])
        if target:
            data[:, 1] = [4.75, 5.25] if name == "D" else [2.75, 7.25]
    elif name in ("B1", "B1n"):
        data = np.array([[7, 2.5, 1.4, 1.3, .85, .85], [9.5, 2.8, 1.4, 1.3, .85, .55],
                         [22, 5.5, 1.5, 1.5, .9, .95], [18.5, 2, 1.8, 1.5, .8, .35]])
        if not target:
            data[:2, 1] += 2.
            data[3, 1:4] = [3.2, 1.3, 2.]
    elif name == "B2":
        data = np.array([[10, 5, 1.5, 1.5, .85, .70], [14, 7, 1.5, 1.5, .85, .70]])
        if not target:
            data[:, 1] = [3.5, 8.5]
    else:
        raise KeyError(name)
    return data


def measurements(name, make_geometry=geometry):
    if name in base["CASES"]:
        return base["observations"](name)
    ranges = ((0, 26), (-2, 24))
    if name in ("B1", "B1n"):
        ranges = ((0, 30), (-4, 26))
    if name == "B2":
        ranges = ((4, 20), (0, 16))
    xs, eyes, samples = [], [], []
    noise = .005 if name == "B1n" else 0.
    target = make_geometry(name, True)
    rng = np.random.default_rng(901)
    for eye, (lo, hi) in enumerate(ranges):
        for u in range(lo, hi+1):
            xs.append(u+4)
            eyes.append(eye)
            light = base["generate"](target, eye, u)[0]
            if noise:
                light += rng.normal(0., noise)
            samples.append(light)
    return ac.Rays(np.array([xs, [4.]*len(xs)]), np.array(eyes), np.array(samples)), noise


def run(name, obs, noise, mode):
    start = base["plane"](geometry(name, False))
    state = ac.lift(rig, start, .995, base["lineage"](len(start.v)))
    options = dict(noise=noise, budget=60, dmax=6 if name == "period6" else 4)
    t = time.perf_counter()
    if mode in ("flat", "flat2"):
        decision = ac.solve(start, obs, "staged" if mode == "flat" else "staged2", **options)
        x = decision.proposal
    else:
        actual, decision = ac.update(rig, state, obs, mode=mode, **options)
        x = ac.from_field(rig, actual)[0].x
    elapsed = time.perf_counter()-t
    log = decision.audit
    assert log["eval"] <= 60 and log["render_calls"] <= log["eval"]
    return dict(case=name, method=mode, decision=decision.tag,
                group=",".join(map(str, log["group"])), seed=log.get("seed", ""),
                eval=log["eval"], columns=log["jac_columns"], move=log["moves"],
                lost=len(log["lost"]), neighbor=len(log["lost_stationary"]),
                low=log.get("low_observability", ""), reload=log.get("reload_error", ""),
                sse=log["sse"], x=x), elapsed


def metrics(row, obs, make_geometry=geometry):
    name = row["case"]
    x = row["x"]
    target, initial = make_geometry(name, True), make_geometry(name, False)
    err = x[:, 1]-target[:, 1]
    ez = 100/x[:, 1]-100/target[:, 1]
    widths = np.max(abs(np.exp(x[:, 2:])-target[:, 2:4]))
    frame = ac.render(base["plane"](initial), x, obs)
    answer = frame.weights.sum(axis=0)
    z = np.divide((100/x[:, 1]) @ frame.weights, answer,
                  out=np.full_like(answer, np.nan), where=answer > 1e-6)
    truth = np.array([base["generate"](target, eye, u-4)[1]
                      for eye, u in zip(obs.eye, obs.xy[0], strict=True)])
    valid = np.isfinite(truth)
    diff = z-truth
    mask = valid[:-1] & valid[1:] & (np.diff(obs.eye) == 0)
    out = {k: v for k, v in row.items() if k != "x"}
    out.update(mae=float(abs(err).mean()), worst=float(abs(err).max()),
               pair_px=float(np.ptp(err)), pair_m=float(np.ptp(ez)), width=widths,
               ds=" ".join(f"{v:.7f}" for v in x[:, 1]),
               pair01=abs(err[0]-err[1]), drift_last=abs(x[-1, 1]-initial[-1, 1]))
    for key, residual in [("ray", diff[valid]), ("edge", np.diff(diff)[mask])]:
        finite = np.isfinite(residual)
        out[key+"_n"] = len(residual)
        out[key+"_miss"] = int(sum(~finite))
        out[key+"_over_m"] = int(sum(abs(residual[finite]) > 1))
        out[key+"_mae_m"] = abs(residual).mean() if finite.all() else ""
        out[key+"_cap_m"] = np.where(finite, np.minimum(abs(residual), 1), 1).mean()
    return {k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v for k, v in out.items()}


def verify(path, rows):
    with path.open(encoding="utf-8", newline="") as f:
        for old, row in zip(csv.DictReader(f), rows, strict=True):
            assert list(old) == list(row)
            for key, val in row.items():
                if old[key] == str(val):
                    continue
                if key in ("case", "method", "group", "seed", "decision", "low", "ds"):
                    raise AssertionError((row["case"], row["method"], key, old[key], val))
                assert np.isclose(float(old[key]), float(val), atol=1e-8, rtol=1e-8)


def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    inputs = {n: measurements(n) for n in experiments}
    delta = np.max(abs(inputs["D"][0].values-inputs["E"][0].values))
    assert delta < 1e-12
    inputs["E"] = inputs["D"]
    all_pred, costs = {}, {}
    for name in experiments:
        for mode in methods:
            all_pred[name, mode], costs[name, mode] = run(name, *inputs[name], mode)
    for mode in methods:
        assert np.array_equal(all_pred["D", mode]["x"], all_pred["E", mode]["x"])
    rows = [metrics(row, inputs[name][0]) for (name, _), row in all_pred.items()]
    path = HERE/"extended.csv"
    if sys.argv[1:] == ["--freeze"]:
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif sys.argv[1:]:
        raise SystemExit("首轮写入用 --freeze")
    verify(path, rows)
    print("same image gap", delta)
    for mode in ("staged", "staged2"):
        opponent = "flat" if mode == "staged" else "flat2"
        diffs = [np.max(abs(all_pred[n, mode]["x"]-all_pred[n, opponent]["x"])) for n in experiments]
        print("screen max diff", mode, max(diffs))
    for name in experiments:
        print(name, *(f"{r['method']}:{r['decision']}:{float(r['mae']):.5g}/{float(r['worst']):.5g}/{r['eval']}"
                      for r in rows if r["case"] == name and r["method"] in ("all2", "staged2")))
    for mode in methods:
        print("ms", mode, round(1000*sum(costs[name, mode] for name in experiments), 2))
    tracemalloc.start()
    run("period6", *inputs["period6"], "staged2")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print("tracked peak bytes, period6", peak)


if __name__ == "__main__":
    main()
