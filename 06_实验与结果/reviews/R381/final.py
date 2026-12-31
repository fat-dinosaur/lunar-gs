"""R381 final predeclared comparison. All estimators share a patch and a cap."""

import csv
from pathlib import Path
import runpy
import sys
import time
import tracemalloc

import numpy as np

HERE = Path(__file__).parent
lab = runpy.run_path(str(HERE/"challenge.py"))
base, ac, rig = lab["base"], lab["ac"], lab["rig"]
experiments = (*lab["experiments"], "L", "O")
methods = ("keep", "independent", "all2", "plane", "local")
old_geometry = lab["geometry"]


def geometry(name, target):
    if name not in ("L", "O"):
        return old_geometry(name, target)
    a = old_geometry("wrong", target)
    if name == "L":
        a[:, 5] = [.2, .6, .95]
        if not target:
            a[2, 2:4] = [.6, .5]
    elif target:
        a[:, 1] = [4.55, 3., 1.45]
    return a


def brief(groups):
    return "/".join(",".join(map(str, g)) for g in groups)


def predict(name, obs, noise, mode):
    start = base["plane"](geometry(name, False))
    opts = dict(noise=noise, budget=60, dmax=6 if name == "period6" else 4)
    if mode != "plane":
        state = ac.lift(rig, start, .995, base["lineage"](len(start.v)))
    begin = time.perf_counter()
    if mode == "plane":
        result = ac.solve(start, obs, mode="local", **opts)
        x = result.proposal
    else:
        saved, result = ac.update(rig, state, obs, mode=mode, **opts)
        x = ac.from_field(rig, saved)[0].x
        static = (result.proposal == ac.from_field(rig, state)[0].x).all(axis=1)
        assert all(np.array_equal(state[k][static], saved[k][static]) for k in state)
    elapsed = time.perf_counter()-begin
    a = result.audit
    assert a["eval"] == a["render_calls"]+a["screened"] <= 60
    if mode in ("local", "plane"):
        if result.tag in ("UNRESOLVED", "LIMIT", "PERIODIC", "SWAP"):
            assert a["moves"] == 0
        else:
            assert a["sse"] <= 4*a["tau"]
    first = [p for p in a.get("coarse", []) if p[1] == 1]
    trials = a["trials"]
    return dict(case=name, method=mode, decision=result.tag, groups=brief(a.get("groups", [])),
                props=brief(a["group"]), eval=a["eval"], screened=a["screened"],
                columns=a["jac_columns"], declined=a["declined"], move=a["moves"],
                lost=len(a["lost"]), neighbor=len(a["lost_stationary"]),
                reload=a.get("reload_error", ""), sse=a["sse"], tau=a["tau"],
                cold="/".join(" ".join(f"{v:.6g}" for v in p[3]) for p in first),
                steps=sum(p[2] for p in first),
                stages=" ".join(p[0]+":"+format(p[2], ".6g") for p in trials),
                subsets=" ".join(f"{p[0]}:{p[2]:.6g}" for p in a.get("subsets", [])),
                interactions=" ".join(f"{p[1]:.6g}" for p in a.get("interaction", [])),
                x=x), elapsed


def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    inputs = {name: lab["measurements"](name, geometry) for name in experiments}
    assert np.max(abs(inputs["E"][0].values-inputs["D"][0].values)) < 1e-12
    inputs["E"] = inputs["D"]
    data, costs = {}, {}
    for name in experiments:
        for mode in methods:
            data[name, mode], costs[name, mode] = predict(name, *inputs[name], mode)
    for mode in methods:
        assert np.array_equal(data["D", mode]["x"], data["E", mode]["x"])
    rows = [lab["metrics"](row, inputs[name][0], geometry) for (name, _), row in data.items()]
    path = HERE/"final.csv"
    if sys.argv[1:] == ["--freeze"]:
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif sys.argv[1:]:
        raise SystemExit("首轮写入用 --freeze")
    lab["verify"](path, rows)
    delta = []
    for name in experiments:
        a, b = data[name, "local"], data[name, "plane"]
        delta.append(np.max(abs(a["x"]-b["x"])))
        print(name, a["decision"], a["eval"], a["cold"], "plane", b["decision"])
    print("screen max diff", max(delta))
    print("ms", {m: round(1000*sum(costs[n, m] for n in experiments), 3) for m in methods})
    tracemalloc.start()
    predict("period6", *inputs["period6"], "local")
    print("period6 interpreter peak bytes", tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()


if __name__ == "__main__":
    main()
