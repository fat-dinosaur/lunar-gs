"""R403 一次性初态封存、训练和整批封存。无评价输入。"""
from pathlib import Path
import sys
import time

import refine82_io as io
from refine82_io import (api, field, algorithm, np, torch, need, load, save,
                         sha, copy, unpack, pack, files, START)


def prepare(src, obs, root):
    need(not root.exists(), "exclusive new destination")
    root.mkdir()
    stage = "inputs"
    try:
        cpu = io.input_check(src)
        for name in ("native.npz", "camera.json", "peaks.npz"):
            copy(src/name, root/name)
        k = io.camera(root)
        inputs = unpack(root/"native.npz")
        gray = io.photo(obs, k, inputs["loss"])
        need(np.isfinite(gray).all(), "image")
        cams = io.backend(k)
        _, mask = api.observations(k, gray, inputs["loss"])
        summary = {}
        for stage in io.ROLES:
            io.check_free()
            io.reset()
            start = time.perf_counter()
            sub = root/stage
            sub.mkdir()
            for name in ("seed.npz", "direct.npz"):
                copy(src/stage/name, sub/name)
            seed = field.read(sub/"seed.npz")
            m = api.Model(k, seed)
            m.guard()
            need(not m.opt.state and all(p.grad is None for p in m.params), "Adam start")
            detail = io.snapshot(m, sub, "initial", cams, mask)
            encoded = field.read(sub/"initial.npz")
            native = unpack(sub/"initial_params.npz")
            fresh = api.Model(k, encoded, native)
            need(io.same(fresh.native(), native) and not fresh.opt.state, "restart")
            err = abs(k.chart(encoded["xyz"])-k.chart(seed["xyz"])).max(0)
            need(err.max() < .002, "device drift")
            original = field.read(root/"old/initial.npz")
            subset = encoded["born"] == 0
            need(all(np.array_equal(encoded[t][subset], original[t]) for t in field.KEYS), "device O")
            detail.update(encoding_px=err.tolist(), seconds=time.perf_counter()-start, **io.budget())
            summary[stage] = detail
            print("step0", stage, len(encoded["id"]), flush=True)
            del m, fresh
        equivalence = {}
        for name in io.ROLES:
            def identical(prev):
                for f in ("initial.npz", "initial_params.npz", "initial_left.npz", "initial_right.npz"):
                    a, b = unpack(root/name/f), unpack(root/prev/f)
                    # mass 是伴随量，会受原子加法末位影响，不参与前向等价关系。
                    for item in (a, b):
                        item.pop("mass", None)
                    if not io.same(a, b):
                        return False
                return True
            equal = next((prev for prev in equivalence if identical(prev)), name)
            equivalence[name] = equal
        doc = dict(study="R403", source=io.PIN, lock=io.LOCK, programs=io.scripts(),
                   inputs=load(root/"camera.json")["input_hashes"], roles=cpu, initial=summary,
                   equivalent=equivalence, orders=io.orders(), rates=list(api.RATES), steps=io.STEPS,
                   seed=io.SEED, tau_m=algorithm.TAU, weight=algorithm.LAMBDA,
                   seconds=time.perf_counter()-START, files=files(root))
        save(root/"ready.json", doc)
        print("initial seal", sha(root/"ready.json"), flush=True)
    except BaseException as exc:
        save(root/"failure.json", dict(stage=stage, error=type(exc).__name__))
        raise


def job(name):
    return (name, "base") if name in io.TRAIN else ("group", name)


def run_one(root, dest, name, k, cams, target, mask, refs, steps):
    start = time.perf_counter()
    io.check_free()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    io.reset()
    role, method = job(name)
    origin = root/role
    dest.mkdir()
    state = field.read(origin/"initial.npz")
    native = unpack(origin/"initial_params.npz")
    m = api.Model(k, state, native)
    need(io.same(m.native(), native) and not m.opt.state and
         all(p.grad is None for p in m.params), "start")
    m.guard()
    for i, side in enumerate(io.SIDES):
        with torch.no_grad():
            packed = io.reader.unpack(m.render(cams[i], measure=True)[0])
        saved = unpack(origin/("initial_"+side+".npz"))
        need(all(np.array_equal(packed[t], saved[t]) for t in packed), "start view")
    update = algorithm.Update(m, method, refs)
    setup = time.perf_counter()
    trace = np.lib.format.open_memmap(dest/"states.npy", mode="w+", dtype=np.float32,
                                      shape=(steps+1, len(state["id"]), 12))
    trace[0] = io.packed(m)
    logs = []
    iteration_s = 0.
    for j in range(steps):
        t = time.perf_counter()
        try:
            row = update.step(cams, target, mask)
        except ValueError:
            trace.flush()
            pack(dest/"partial.npz", complete_steps=np.asarray(j), diagnostics=np.asarray(logs),
                 **m.native())
            raise
        torch.cuda.synchronize()
        iteration_s += time.perf_counter()-t
        trace[j+1] = io.packed(m)
        logs.append(row)
    trace.flush()
    del trace
    pack(dest/"history.npz", step=np.arange(1, steps+1), diagnostics=np.asarray(logs))
    opt = {}
    for tag, par in zip(api.PARAMS, m.params, strict=True):
        rec = m.opt.state[par]
        need(int(rec["step"].item()) == steps, "Adam steps")
        for key, v in rec.items():
            opt[tag+"_"+key] = api.array(v)
    need(all(np.isfinite(v).all() for v in opt.values()), "Adam states")
    pack(dest/"adam.npz", **opt)
    trained = time.perf_counter()
    detail = io.snapshot(m, dest, "final", cams, mask)
    cost = io.budget()
    end = time.perf_counter()
    cost.update(total_s=end-start, setup_s=setup-start, step_s=iteration_s,
                train_io_s=trained-setup, read_s=end-trained)
    save(dest/"complete.json", dict(name=name, origin=role, method=method, seed=io.SEED,
                                    steps=steps, start=sha(origin/"initial_params.npz"),
                                    geometry=detail, cost=cost))
    print(name, round(cost["total_s"], 3), cost["reserved_MiB"], flush=True)


def fit(obs, root):
    ready = load(root/"ready.json")
    need(sha(root/"ready.json") == sha(io.HOME/"ready.json") and
         ready["programs"] == io.scripts() and ready["orders"] == io.orders() and
         files(root) == dict(ready["files"], **{"ready.json": sha(root/"ready.json")}),
         "initial seal")
    stage = "backend"
    try:
        k = io.camera(root)
        domain = unpack(root/"native.npz")
        photo = io.photo(obs, k, domain["loss"])
        cams = io.backend(k)
        target, mask = api.observations(k, photo, domain["loss"])
        refs = algorithm.references(io.read_pair(root/"old", "initial"), domain["old"])
        reports = {}
        for b, order in enumerate(ready["orders"]):
            prefix = f"b{b}"
            (root/prefix).mkdir()
            for name in order:
                stage = prefix+"/"+name
                dest = root/stage
                try:
                    run_one(root, dest, name, k, cams, target, mask, refs, io.STEPS)
                    reports[stage] = sha(dest/"complete.json")
                except ValueError as exc:
                    # 只隔离本臂的数值/视口越界。其余合同错误阻断全批。
                    if str(exc) != "parameter guard":
                        raise
                    save(dest/"failure.json", dict(stage=stage, error=str(exc)))
                    reports[stage] = None
                    print(stage, "guard failure", flush=True)
            save(root/(prefix+".json"), dict(order=order, runs={key: reports[prefix+"/"+key] for key in order}))
        stage = "seal"
        save(root/"predictions.json", dict(study="R403", ready=sha(root/"ready.json"),
             runs=reports, seconds=time.perf_counter()-START, files=files(root)))
        print("sealed", sha(root/"predictions.json"), flush=True)
    except BaseException as exc:
        save(root/"failure.json", dict(stage=stage, error=type(exc).__name__))
        raise


if __name__ == "__main__":
    mode, out, obs, *extra = sys.argv[1:]
    dest = Path(out)
    need(dest.name == "R403", "target")
    if mode == "ready" and len(extra) == 1:
        prepare(Path(extra[0]), Path(obs), dest)
    elif mode == "train" and not extra:
        fit(Path(obs), dest)
    else:
        raise SystemExit("ready OUT R384 R401 | train OUT R384")
