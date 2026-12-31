"""R387 一次性单进程训练。真实模式仅读两个已封存包。"""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_CACHE_DISABLE"] = "1"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

from pathlib import Path
from time import perf_counter as now, process_time
import random
import sys

import numpy as np
import psutil
import scipy
import torch

import evidence as e
import stereo78 as s
import stereo78_read as reader
from evidence import need, pack, save, unpack, sha

ARMS = ("sparse", "swap", "nearest", "row", "repeat")
STEPS = 60
SEED = 78
START = now()


def reset():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def timer():
    torch.cuda.synchronize()
    return now()


def budget():
    elapsed = timer()-START
    free = torch.cuda.mem_get_info()[0]/2**20
    need(elapsed <= 1800 and free >= 256, "time/device pressure")
    return dict(reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                allocated_MiB=torch.cuda.max_memory_allocated()/2**20, free_MiB=free,
                process_peak_MiB=psutil.Process().memory_info().peak_wset/2**20)


def summarize(v, gray8, mask, old):
    def count(m):
        a = v["alpha"][m]
        diff = v["image"][m].astype(float)-gray8[m]/255.
        return dict(n=int(m.sum()), positive=int((a > 1.e-6).sum()), half=int((a >= .5).sum()),
                    mse=float(np.mean(diff**2)) if len(a) else None)
    return dict(full=count(mask), prior=count(old), rest=count(mask & ~old))


def groups(pair, state, D):
    hit = np.stack([v["mass"] > 0 for v in pair])
    rad = np.stack([v["radius"] > 0 for v in pair])
    prev = np.isfinite(D.ravel()[state["id"]])
    need(not (hit & ~rad).any(), "mass without radius")
    def group(m):
        a, b = hit[:, m]
        return dict(n=int(m.sum()), both=int((a & b).sum()), left=int((a & ~b).sum()),
                    right=int((b & ~a).sum()), neither=int((~a & ~b).sum()),
                    mass=[float(v["mass"][m].sum(dtype=float)) for v in pair])
    return dict(prior=group(prev), added=group(~prev), radii=rad.sum(1).tolist())


def drift(k, native, state):
    q = k.chart(state["xyz"])
    p = native["p"].astype(float)
    right = k.project(state["xyz"], 1)
    delta = abs(q-p)
    err = float(abs(right[:, 0]-(p[:, 0]-p[:, 2]+k.offset)).max())
    need(delta.max() < .002 and err < .002, "physical projection")
    return dict(uvD_px=delta.max(0).tolist(), right_px=err,
                old_D_outside=int(((q[:, 2] < 48) | (q[:, 2] > 396)).sum()),
                old_axis_outside=int(((native["s"] < -11) | (native["s"] > -1.5)).any(1).sum()))


@torch.no_grad()
def compare_model(m, cams, pair):
    checks = []
    for i, cam in enumerate(cams):
        out = reader.unpack(m.render(cam, measure=True)[0])
        chk = reader.witness(out, pair[i])
        need(chk["max_gray"] < 1.e-5 and chk["max_alpha"] < 1.e-5 and
             chk["max_z_mm"] < .02 and chk["lost"] == chk["gained"] == 0, "reload")
        checks.append(chk)
    return checks


def snapshot(root, phase, m, k, cams, gray, mask, loss, old, D):
    field, native = m.export(), m.native()
    filename = root/(phase+".npz")
    pack(filename, **field)
    pack(root/(phase+"_params.npz"), **native)
    loaded, pair, info = reader.reload_pair(filename, k, cams, mask)
    need(all(np.array_equal(field[t], loaded[t]) for t in s.KEYS), "state readback")
    checks = compare_model(m, cams, pair)
    desc = [summarize(v, gray[i], loss[i], old[i]) for i, v in enumerate(pair)]
    for eye, v in zip(("left", "right"), pair, strict=True):
        pack(root/(phase+"_"+eye+".npz"), **v)
    info.update(projection=drift(k, native, field), support=groups(pair, loaded, D),
                reload=checks, eyes=desc)
    return info


def actions(start, end, k):
    need(all(np.array_equal(start[t], end[t]) for t in s.META), "topology")
    a, b = [s.covariance(d["quat"].astype(float), d["scale"].astype(float)) for d in (start, end)]
    ax = k.chart(start["xyz"])
    bx = k.chart(end["xyz"])
    values = dict(position_mm=1000*np.linalg.norm(start["xyz"].astype(float)-end["xyz"], axis=1),
                  D_px=abs(ax[:, 2]-bx[:, 2]),
                  covariance_relative=np.linalg.norm(a-b, axis=(1, 2))/np.linalg.norm(a, axis=(1, 2)),
                  alpha=abs(start["alpha"]-end["alpha"]), gray=abs(start["gray"]-end["gray"]),
                  axis_m=np.max(abs(start["scale"]-end["scale"]), axis=1),
                  rotation=np.minimum(np.linalg.norm(start["quat"]-end["quat"], axis=1),
                                      np.linalg.norm(start["quat"]+end["quat"], axis=1)))
    return {t: dict(changed=int((a > 0).sum()), mean=float(a.mean()), max=float(a.max()))
            for t, a in values.items()}


def encode(root, k, seed):
    original = s.Model(k, seed)
    original.guard()
    field = original.export()
    error = np.max(abs(k.chart(field["xyz"])-k.chart(seed["xyz"])), axis=0)
    need(error.max() < .002, "initial projection error")
    pack(root/"seed.npz", **seed)
    pack(root/"restart.npz", **original.native())
    pack(root/"encoded.npz", **field)
    return error.tolist()


def train(root, name, k, cams, gray, D, loss, old, obs, mask, source, steps):
    reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    budget()
    begin = timer()
    cpu = process_time()
    sub = root/name
    sub.mkdir()
    pack(sub/"providers.npz", source=source)
    if name == "repeat":
        # 新模型只取冻结的初态，不拷贝优化历史。
        start = root/"nearest"
        for file in ("seed.npz", "encoded.npz", "restart.npz"):
            with (sub/file).open("xb") as dest:
                dest.write((start/file).read_bytes())
        seed_err = np.max(abs(k.chart(unpack(sub/"seed.npz")["xyz"])-
                              k.chart(unpack(sub/"encoded.npz")["xyz"])), axis=0).tolist()
    else:
        seed_err = encode(sub, k, s.seed(k, e.CORE, D, gray[0], source))
    first = unpack(sub/"encoded.npz")
    native = unpack(sub/"restart.npz")
    m = s.Model(k, first, native)
    m.guard()
    need(not m.opt.state and all(x.grad is None for x in m.params), "stale optimizer")
    setup = timer()
    t0 = snapshot(sub, "initial", m, k, cams, gray, mask, loss, old, D)
    need(all(np.array_equal(v, native[t]) for t, v in m.native().items()), "restart block")
    if name == "repeat":
        for file in ("initial.npz", "initial_params.npz", "providers.npz"):
            need(sha(sub/file) == sha(start/file), "unequal repeat start")
        for eye in ("left", "right"):
            a, b = [unpack(where/("initial_"+eye+".npz")) for where in (start, sub)]
            need(all(np.array_equal(a[t], b[t]) for t in ("image", "alpha", "z", "radius")),
                 "unequal repeat read")
    launch = timer()
    history = []
    for j in range(steps):
        history.append(m.step(cams, obs, mask))
        if (j+1) % 10 == 0:
            budget()
    finish = timer()
    trace = np.array(history)
    pack(sub/"history.npz", mse=trace[:, :2], grad_norm=trace[:, 2:])
    need((trace[:, 2:].max(0) > 0).all(), "inactive parameter")
    need(all(v["step"].item() == steps for v in m.opt.state.values()) and len(m.opt.state) == 5, "Adam steps")
    t1 = snapshot(sub, "final", m, k, cams, gray, mask, loss, old, D)
    moved = actions(first, m.export(), k)
    need(all(r["changed"] > 0 for r in moved.values()), "no physical effect")
    end = timer()
    result = dict(seed_error_px=seed_err, initial=t0, final=t1, effects=moved,
                  max_gradient_norm=trace[:, 2:].max(0).tolist())
    cost = dict(build_s=setup-begin, initial_s=launch-setup, train_s=finish-launch,
                final_s=end-finish, wall_s=end-begin, cpu_s=process_time()-cpu, **budget())
    save(sub/"report.json", result)
    save(sub/"cost.json", cost)
    print(name, t0["kernels"], [round(g["full"]["mse"], 7) for g in t1["eyes"]],
          round(cost["wall_s"], 2), cost["reserved_MiB"], flush=True)
    return result, cost


def pairwise(root, first, second, phase, loss):
    a, b = root/first, root/second
    p, q = [unpack(w/(phase+".npz")) for w in (a, b)]
    same_ids = np.array_equal(p["id"], q["id"])
    common, ia, ib = np.intersect1d(p["id"], q["id"], return_indices=True)
    equal = np.ones(len(common), bool)
    for key in s.KEYS:
        delta = p[key][ia] != q[key][ib]
        equal &= ~(delta.any(1) if delta.ndim == 2 else delta)
    r = dict(same_ids=same_ids, common=len(common), equal=int(equal.sum()), eyes=[])
    if same_ids:
        shift = np.linalg.norm(p["xyz"].astype(float)-q["xyz"], axis=1)*1000
        r["mean_mm"], r["max_mm"] = float(shift.mean()), float(shift.max())
    for i, eye in enumerate(("left", "right")):
        u, v = [unpack(w/(phase+"_"+eye+".npz")) for w in (a, b)]
        m = loss[i]
        both = (u["alpha"] >= .5) & (v["alpha"] >= .5) & m
        mm = abs(u["z"][both].astype(float)-v["z"][both])*1000
        r["eyes"].append(dict(both=int(both.sum()), max_mm=float(mm.max(initial=0.)),
                              mean_mm=float(mm.mean()) if len(mm) else None,
                              above_0_1mm=int((mm > .1).sum()),
                              mean_gray_gap=float(abs(u["image"][m]-v["image"][m]).mean(dtype=float)),
                              mean_alpha_gap=float(abs(u["alpha"][m]-v["alpha"][m]).mean(dtype=float))))
    return r


def run(folder, root):
    need(not root.exists(), "new output directory required")
    root.mkdir()
    stage = "input"
    try:
        k, gray, D, loss, old, info = e.source(folder, root)
        stage = "calibration"
        mapping = s.providers(D)
        mapping["repeat"] = mapping["nearest"]
        n, r = mapping["nearest"], mapping["row"]
        info["different_provider"] = int((n != r).sum())
        info["different_D"] = int((D.ravel()[n] != D.ravel()[r]).sum())
        info["relocated"] = int(((mapping["swap"] >= 0) & ~np.isfinite(D)).sum())
        info["empty_rows"] = int((~np.isfinite(D).any(1)).sum())
        gs = s.render41.load_graphdeco()
        cams = k.cameras(gs)
        obs, mask = s.observations(k, gray.astype(np.float32)/255., loss)
        settings = dict(**info, arms=ARMS, steps=STEPS, rates=s.RATES, seed=SEED,
                        torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
                        threads=torch.get_num_threads(), input_index=e.INDEX)
        save(root/"settings.json", settings)
        rows, costs = {}, {}
        for stage in ARMS:
            rows[stage], costs[stage] = train(root, stage, k, cams, gray, D, loss, old, obs, mask,
                                               mapping[stage], STEPS)
        stage = "comparison"
        pairs = {}
        for a, b in (("sparse", "swap"), ("sparse", "nearest"), ("sparse", "row"),
                     ("nearest", "row"), ("nearest", "repeat")):
            pairs[a+"_"+b] = {phase: pairwise(root, a, b, phase, loss) for phase in ("initial", "final")}
        for b in ("swap", "nearest", "row"):
            check = pairs["sparse_"+b]["initial"]
            need(check["common"] == check["equal"], "shared original drift")
        need(pairs["nearest_repeat"]["initial"]["equal"] == D.size, "repeat")
        save(root/"results.json", dict(input=info, rows=rows, pairs=pairs))
        save(root/"cost.json", dict(arms=costs, total_s=timer()-START, cpu_s=process_time(),
                                    **budget()))
        stage = "seal"
        files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
        save(root/"manifest.json", dict(inputs=info["input_hashes"], files=files))
    except BaseException as exc:
        save(root/"failure.json", dict(stage=stage, exception=type(exc).__name__))
        raise


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("frozen.py R384_ROOT NEW_OUTPUT")
    run(Path(sys.argv[1]), Path(sys.argv[2]))
