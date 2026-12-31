"""R403 锁后单独进程复算。逐步查物理界和冻结行、末次 Adam、双眼真实重画。"""
from pathlib import Path
import sys
import time

import refine82_io as io
from refine82_io import api, np, torch, unpack, load, sha, need, files, field, reader


def trace(folder, before, after, mode):
    t = np.load(folder/"states.npy", mmap_mode="r", allow_pickle=False)
    n = len(before["id"])
    need(t.shape == (61, n, 12) and t.dtype == np.float32, "trajectory")
    old = before["born"] == 0
    freeze = mode in ("mean", "double", "freeze", "mix")
    def stack(row):
        return np.concatenate([row[k] for k in api.PARAMS], axis=1)
    need(np.array_equal(stack(before), t[0]) and np.array_equal(stack(after), t[-1]), "ends")
    hold = t[0, old] if freeze else None
    for j in range(61):
        row = t[j]
        need(np.isfinite(row).all() and (row[:, 2] > 0).all() and (abs(row[:, 7:10]) < 30).all()
             and (abs(row[:, 10:]) < 20).all() and
             np.max(abs(np.linalg.norm(row[:, 3:7], axis=1)-1)) < 2.e-6, "trajectory guard")
        if freeze:
            need(np.array_equal(row[old], hold), "O changed")
        if mode == "gray":
            need(np.array_equal(row[:, :-1], t[0, :, :-1]), "geometry changed")
    hist, adam = unpack(folder/"history.npz"), unpack(folder/"adam.npz")
    log = hist["diagnostics"]
    need(np.array_equal(hist["step"], np.arange(1, 61)) and log.shape == (60, 16) and
         np.isfinite(log).all() and (log[:, :2] >= 0).all(), "log")
    cut, worst = 0, 0.
    for tag, length, rate in zip(api.PARAMS, api.DIMS, api.RATES, strict=True):
        need(adam[tag+"_step"].item() == 60, "step count")
        m, v = [adam[tag+"_"+key].astype(float) for key in ("exp_avg", "exp_avg_sq")]
        need(m.shape == v.shape == (n, length) and (v >= 0).all(), "Adam")
        if freeze:
            need(not m[old].any() and not v[old].any(), "frozen moments")
        x = t[-2, :, cut:cut+length].astype(float)
        expected = x-rate*m/(1-.9**60)/(np.sqrt(v/(1-.999**60))+1.e-10)
        if tag == "q" and mode != "gray":
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
            if freeze:
                expected[old] = x[old]
        delta = np.abs(expected-after[tag])
        need((delta <= 5.e-6+4*np.spacing(abs(after[tag]))).all(), "last step")
        worst = max(worst, float(delta.max()))
        cut += length
    return dict(last_step_max=worst, negative=[int(log[:, i].sum()) for i in (10, 14)],
                lowest_m2=[float(log[:, i].min()) for i in (11, 15)])


def recheck(k, cams, mask, sub, phase, seed):
    f = field.read(sub/(phase+".npz"))
    p = unpack(sub/(phase+"_params.npz"))
    need(all(np.array_equal(f[t], seed[t]) and np.array_equal(p[t], seed[t])
             for t in api.META), "lineage")
    k.inspect(f)
    chart = p["p"].astype(float)
    z = k.fx*k.base/chart[:, 2]
    xyz = np.column_stack(((chart[:, 0]-k.cx)*z/k.fx, (chart[:, 1]-k.cy)*z/k.fy, z))
    q = p["q"].astype(float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for actual, expected in [(f["xyz"], xyz), (f["quat"], q), (f["scale"], np.exp(p["s"].astype(float))),
                             (f["gray"], 1/(1+np.exp(-p["c"].ravel().astype(float)))),
                             (f["alpha"], 1/(1+np.exp(-p["a"].ravel().astype(float))))]:
        np.testing.assert_allclose(actual, expected, atol=4.e-7, rtol=2.e-6)
    gap = float(abs(k.chart(f["xyz"])-chart).max())
    need(gap < .002, "pixel units")
    err = 0.
    for i, side in enumerate(io.SIDES):
        stored = unpack(sub/(phase+"_"+side+".npz"))
        live, _ = reader.direct(f, cams[i], mask[i])
        for key in ("image", "alpha", "z", "radius"):
            need(np.array_equal(stored[key], live[key]), "second process "+key)
        np.testing.assert_allclose(stored["mass"], live["mass"], rtol=2.e-5, atol=1.e-7)
        need(np.array_equal(stored["mass"] > 0, live["mass"] > 0), "contribution")
        err = max(err, float(abs(live["mass"]-stored["mass"]).max()))
    return dict(gap_px=gap, mass_gap=err)


def inspect(root):
    seal = load(root/"predictions.json")
    need(sha(root/"predictions.json") == sha(io.HOME/"predictions.json"), "prediction lock")
    need(sha(root/"ready.json") == sha(io.HOME/"ready.json") == seal["ready"], "step0 lock")
    before = load(root/"ready.json")
    need(before["programs"] == io.scripts() and before["orders"] == io.orders() and
         before["files"].items() <= seal["files"].items(), "inputs")
    need(files(root) == dict(seal["files"], **{"predictions.json": seal_digest(root)}), "snapshot")
    k = io.camera(root)
    cams = io.backend(k)
    mask = api.tensor(unpack(root/"native.npz")["loss"])
    rows, replay, seen = {}, {}, []
    for name in io.ROLES:
        seed = field.read(root/name/"seed.npz")
        replay[name] = recheck(k, cams, mask, root/name, "initial", seed)
    for b, order in enumerate(before["orders"]):
        block = load(root/f"b{b}.json")
        need(block["order"] == order, "schedule")
        for name in order:
            key = f"b{b}/{name}"
            seen.append(key)
            folder = root/key
            marker = seal["runs"][key]
            if marker is None:
                need((folder/"failure.json").exists(), "unrecorded")
                rows[key] = None
                continue
            need(sha(folder/"complete.json") == marker == block["runs"][name], "job")
            info = load(folder/"complete.json")
            role = "group" if name in io.EXTRA else name
            mode = name if name in io.EXTRA else "base"
            need(info["start"] == sha(root/role/"initial_params.npz") and info["seed"] == 78
                 and info["steps"] == 60 and info["method"] == mode and info["origin"] == role,
                 "job contract")
            raw = unpack(root/role/"initial_params.npz")
            after = unpack(folder/"final_params.npz")
            rows[key] = trace(folder, raw, after, mode)
            replay[key] = recheck(k, cams, mask, folder, "final", raw)
        io.check_free()
    need(set(seen) == set(seal["runs"]), "missing job")
    return dict(seal=seal_digest(root), files=len(seal["files"]),
                bytes=sum((root/f).stat().st_size for f in seal["files"]),
                trajectories=rows, replay=replay, seconds=time.perf_counter()-io.START, **io.budget())


def seal_digest(root):
    return sha(root/"predictions.json")


if __name__ == "__main__":
    result = inspect(Path(sys.argv[1]))
    io.save(io.HOME/"audit.json", result)
    print("checked", len(result["replay"]), "pairs", len(result["trajectories"]), "runs")
