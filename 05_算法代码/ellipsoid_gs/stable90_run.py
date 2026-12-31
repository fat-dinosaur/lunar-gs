"""R410 独立实验。只从既有 photo 设备初态冷重启。"""
from pathlib import Path
import sys
import time
import refine82_io as io
from refine82_io import api, np, torch, sha, load, unpack, save, pack, need, field
import stable90 as st

HOME = io.HOME.parent/"R410"
READY = "ef03c11e48a471c1dfee34cd6330e00ba102fdb0a32ed36041cc35d812a160fe"
SEAL = "bc5ed7d485be5f9e89c89b4ca971ffd1d8ab7cd91e49f50301a11efc0bf78afa"
ORDER = ("base", "limit", "freeze", "freeze", "limit", "base")


def masks(k):
    m = np.zeros((2, k.height, k.width), bool)
    m[0, 34:418, 1184:1696] = True
    m[1, 34:418, 18:1905] = True
    need(m.sum((1, 2)).tolist() == [196608, 724608], "mask")
    return m


def prepare(src, out):
    need(sha(src/"ready.json") == READY and sha(src/"predictions.json") == SEAL, "input seal")
    r, manifest = load(src/"ready.json"), load(src/"predictions.json")
    need(r["seed"] == 78 and r["steps"] == 60 and r["rates"] == list(api.RATES), "budget")
    for key in ("stereo78.py", "stereo78_read.py", "field.py", "refine82_io.py"):
        need(sha(io.CODE/key) == r["programs"][key], "training runtime")
    for key in ("camera.json", "photo/initial.npz", "photo/initial_params.npz",
                "photo/initial_left.npz", "photo/initial_right.npz"):
        need(sha(src/key) == r["files"][key] == manifest["files"][key], "input file")
        io.copy(src/key, out/Path(key).name)
    state = field.read(out/"initial.npz")
    need(len(state["id"]) == 196608, "count")
    k = io.camera(out)
    k.inspect(state)
    return k, state


def trial(out, tag, arm, k, cams, obs, mask, state, native):
    start = time.perf_counter()
    folder = out/tag
    folder.mkdir()
    io.check_free()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    io.reset()
    m = api.Model(k, state, native)
    need(not m.opt.state and io.same(m.native(), native), "cold restart")
    m.guard()
    control = st.Control(m, state, arm)
    for cam, side in zip(cams, io.SIDES):
        ref = unpack(out/("initial_"+side+".npz"))
        with torch.no_grad():
            a = io.reader.unpack(m.render(cam, measure=True)[0])
        need(all(np.array_equal(a[t], ref[t]) for t in a), "initial render")
    log = []
    trace = np.lib.format.open_memmap(folder/"states.npy", mode="w+", dtype=np.float32,
                                      shape=(61, len(m.p), 12))
    trace[0] = io.packed(m)
    train_s = 0.
    for i in range(60):
        t = time.perf_counter()
        loss = m.step(cams, obs, mask)
        control.apply()
        torch.cuda.synchronize()
        train_s += time.perf_counter()-t
        trace[i+1] = io.packed(m)
        log.append(loss)
    trace.flush()
    del trace
    pack(folder/"history.npz", steps=np.arange(1, 61), log=np.asarray(log), hits=api.array(control.hits))
    adam = {}
    for key, v in zip(api.PARAMS, m.params, strict=True):
        need(m.opt.state[v]["step"].item() == 60, "optimizer")
        for prop, value in m.opt.state[v].items():
            adam[key+"_"+prop] = api.array(value)
    pack(folder/"adam.npz", **adam)
    detail = io.snapshot(m, folder, "final", cams, mask)
    info = dict(arm=arm, seed=78, steps=60, initial=sha(out/"initial_params.npz"),
                train_s=train_s, elapsed=time.perf_counter()-start, read=detail, **io.budget())
    save(folder/"complete.json", info)
    print(tag, round(train_s, 2), info["reserved_MiB"], flush=True)


def main(src, photos, out):
    need(out.name == "R410" and not out.exists(), "new run")
    out.mkdir()
    stage = "inputs"
    try:
        k, scene = prepare(src, out)
        native = unpack(out/"initial_params.npz")
        use = masks(k)
        gray = io.photo(photos, k, use)
        cams = io.backend(k)
        target, mask = api.observations(k, gray, use)
        programs = {p.name: sha(p) for p in [Path(__file__), Path(st.__file__), HOME/"LOCK.md",
                                               HOME/"synthetic.py", HOME/"PLAN.md"]}
        save(out/"start.json", dict(order=ORDER, base=READY, inputs=io.load(out/"camera.json")["input_hashes"]["inputs"],
                                    scripts=programs, seed=78, rates=api.RATES, files=io.files(out)))
        for i, arm in enumerate(ORDER):
            stage = f"b{i//3}_{arm}"
            trial(out, stage, arm, k, cams, target, mask, scene, native)
        stage = "seal"
        save(out/"predictions.json", dict(order=ORDER, start=sha(out/"start.json"),
                                         seconds=time.perf_counter()-io.START, files=io.files(out)))
        print("seal", sha(out/"predictions.json"))
    except BaseException as exc:
        save(out/"failure.json", dict(stage=stage, error=type(exc).__name__))
        raise


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
