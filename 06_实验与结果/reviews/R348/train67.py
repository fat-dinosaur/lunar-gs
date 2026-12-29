"""E067 共用一次 D 前缀，测量状态克隆和条件干预，不接入扫描与评分。"""
import copy
from pathlib import Path
import random
import shutil
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GS = ROOT/"05_算法代码/ellipsoid_gs"
sys.path[:0] = [str(HERE), str(GS)]
from fork67 import (ARMS, KEYS, SECOND, advance_locked, check_locked, check_transition,
                    clone, compare_trees, inherit, locked, values)
import train65 as d65
from train import (Model, PHASE, REC, cameras, checkpoint, create, files, load_graphdeco,
                   metrics, need, observations, save, sha, tensor)
from patch65 import terms

SHARED = ("init.npz", "init_view.npz", "init_right.npz",
          "mid.npz", "mid_view.npz", "mid_right.npz", "change40.npz", "change1.npz")


def sources():
    result = d65.sources()
    protocol = REC.parent/"protocols"
    terrain = GS.parent/"terrain_splat/src/terrain_splat"
    for p in (HERE/"train67.py", HERE/"fork67.py", HERE/"PLAN.md",
              HERE/"test_branching.py", HERE/"test_momentum.py",
              protocol/"E067_同场分支.md", protocol/"E067.json",
              *[terrain/x for x in ("__init__.py", "consensus.py", "surfel.py", "tangent.py")]):
        result[p.relative_to(ROOT).as_posix()] = sha(p)
    return result


def seed():
    torch.manual_seed(62)
    np.random.seed(62)
    random.seed(62)


def rng(device):
    # 记录当前主进程单卡状态；无工作线程和额外取样器。
    state = dict(torch_cpu=torch.get_rng_state(), numpy=np.random.get_state(),
                 python=random.getstate())
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore(state, device):
    torch.set_rng_state(state["torch_cpu"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)
    compare_trees(state, rng(device))


def snapshot(model, state, path):
    """纯张量/数字数据，不保存模型类、可执行对象或机器路径。"""
    def portable(v):
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().clone()
        if isinstance(v, np.ndarray):
            return torch.from_numpy(v.astype(np.int64) if v.dtype == np.uint32 else v.copy())
        if isinstance(v, dict):
            return {k: portable(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(portable(val) for val in v)
        return v
    raw = portable(dict(step=60, keys=KEYS, rig=vars(model.k), state=values(model), rng=state))
    torch.save(raw, path)
    back = torch.load(path, map_location="cpu", weights_only=True)
    compare_trees(raw, back)
    return sha(path)


@torch.no_grad()
def patches(model, samples, photo):
    """评估当前原始优化状态。补丁不参与 D 训练；每个像素只归属一个偏移。"""
    images, valid, support = samples
    result = []
    for eye in (0, 1):
        seen = set()
        weight = 0
        losses = []
        for step in range(1, 65):
            _, extra, gate, ox, oy = terms(model, eye, images, valid, step, "DP", support)
            need((ox, oy) not in seen and 0 <= ox < 8 and 0 <= oy < 8
                 and gate.shape == images[eye, oy::8, ox::8].shape, "offset coverage")
            seen.add((ox, oy))
            n = gate.numel()
            weight += n
            losses.append(torch.stack((extra.double()*n, gate.double().sum(),
                                       (gate > 0).sum().double())))
        need(weight == images[eye].numel() and len(seen) == 64, "grid size")
        loss, mass, active = torch.stack(losses).sum(0).tolist()
        need(np.isfinite([loss, mass, active]).all() and 0 <= mass <= active <= weight, "patch")
        result.append(dict(pixels=weight, offsets=64, loss=loss/weight, raw=loss/(.003*weight),
                           gate_positive=int(active), gate_mean=mass/weight,
                           valid=photo[eye]["n"], half_coverage=photo[eye]["coverage"]))
    return dict(left=result[0], right=result[1], patch=sum(r["loss"] for r in result),
                patch_raw=sum(r["raw"] for r in result))


def change(model, j, names, path, cam, images, ok, stats):
    before = metrics([model.read(c) for c in cam], images, ok)
    previous = model.export()
    new, event = model.evolve("axis", j)
    inherit(model, new, j, names)
    proof = check_transition(model, new, j, names)
    event["before"] = before
    event["after"] = metrics([new.read(c) for c in cam], images, ok)
    now = new.export()
    lost = np.setdiff1d(previous["id"], now["id"])
    parent = now["parent"][now["born"] == j]
    children = now["id"][now["born"] == j]
    gone = np.setdiff1d(lost, parent)
    need(len(lost) == event["removed"]+event["split"] and
         len(gone) == event["removed"] and len(parent) == 2*event["split"] and
         np.array_equal(parent[::2], parent[1::2]), "lineage")
    p = path/f"change{j}.npz"
    np.savez(p, gone=gone, parent=parent, children=children)
    shutil.copyfile(p, path/f"change{j//40}.npz")
    stats["changes"].append(event)
    return new, proof


def differences(a, b):
    with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
        need(set(left.files) == set(right.files), "repeat fields")
        out = {}
        for key in left.files:
            x, y = left[key], right[key]
            need(x.shape == y.shape and x.dtype == y.dtype, "fixed budget")
            out[key] = dict(changed=int(np.count_nonzero(x != y)),
                            max_abs=float(np.max(np.abs(x.astype(float)-y), initial=0.)))
    return out


def run_branching(model, data, cam, images, ok, samples, out, cfg, save_stage=checkpoint):
    """共享主路径，CPU 测试仅注入假相机、设备和重载工厂。"""
    device = model.p.device
    gpu = device.type == "cuda"
    need(samples[0].shape == samples[1].shape == samples[2].shape and
         bool((samples[1].sum((1, 2)) > 0).all()), "input")
    need(not out.exists(), "new run")
    out.mkdir(parents=True)
    save(out/"settings.json", cfg)
    base = out/ARMS[0]
    base.mkdir()
    table = {"common": {}, "branches": {}}
    stats = dict(method="D", phases={}, changes=[], trace=[], gradients=[])

    def begin():
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def elapsed(start):
        if gpu:
            torch.cuda.synchronize()
        return time.perf_counter()-start

    def observe(path, name, m, log):
        phase = save_stage(path, name, m, cam, images, ok, data)
        log["phases"][name] = phase
        return patches(m, samples, phase["photo"])

    def step(m, names, j, log):
        cost, penalty = advance_locked(m, names, d65.advance, "D", j, cam, *samples, log)
        if j == 1 or j % 10 == 0:
            log["trace"].append([j, float(cost), float(penalty)])

    started = begin()
    table["common"]["init"] = observe(base, "init", model, stats)
    for j in range(1, 61):
        step(model, (), j, stats)
        if j == 40:
            model, table["change40"] = change(model, j, (), base, cam, images, ok, stats)
    table["common"]["mid"] = observe(base, "mid", model, stats)
    state = rng(device)
    master = clone(model)
    table["mid_state_sha256"] = snapshot(master, state, out/"mid_state.pt")
    table["common_seconds"] = elapsed(started)
    table["common_peak"] = torch.cuda.max_memory_reserved() if gpu else 0
    print("mid", master.n, "common seconds", round(table["common_seconds"], 2), flush=True)

    # 全冻参照只作相同的重载，避免空跑 60 次引入新的舍入或状态写入。
    fixed = clone(master)
    fixed_stats = save_stage(out, "frozen", fixed, cam, images, ok, data)
    compare_trees(values(master), values(fixed), True)
    compare_trees(fixed_stats, stats["phases"]["mid"])
    for suffix in (".npz", "_view.npz", "_right.npz"):
        need(sha(base/("mid"+suffix)) == sha(out/("frozen"+suffix)), "frozen reload")
    table["frozen_equals_mid"] = True
    del fixed
    for arm in ARMS:
        path = out/arm
        if path != base:
            path.mkdir()
            for key in SHARED:
                shutil.copyfile(base/key, path/key)
        rec = copy.deepcopy(stats)
        rec["method"] = arm
        names = locked(arm)
        diag = dict(locked=list(names), second=arm in SECOND)
        t = begin()
        branch = clone(master)
        restore(state, device)
        diag["clone_matches"] = True
        for j in range(61, 121):
            step(branch, names, j, rec)
            if j == 80 and arm in SECOND:
                branch, diag["change80"] = change(branch, j, names, path, cam, images, ok, rec)
        diag["adam_step"] = check_locked(master, branch, names, arm in SECOND)
        need(all(diag["adam_step"][k] == (60 if k in names else 120) for k in KEYS),
             "Adam update count")
        diag["final"] = observe(path, "final", branch, rec)
        compare_trees(values(master), values(model), True)
        diag["prefix_unchanged"] = True
        diag["suffix_seconds"] = elapsed(t)
        rec["training_and_io_seconds"] = table["common_seconds"]+diag["suffix_seconds"]
        rec["max_allocated"] = torch.cuda.max_memory_allocated() if gpu else 0
        rec["max_reserved"] = torch.cuda.max_memory_reserved() if gpu else 0
        save(path/"stats.json", rec)
        table["branches"][arm] = diag
        print(arm, branch.n, round(diag["suffix_seconds"], 2), diag["final"]["patch"], flush=True)
        del branch
    table["repeat"] = {name: differences(base/name, out/"REP"/name) for name in
                       ("final.npz", "final_view.npz", "final_right.npz", "change80.npz")}
    save(out/"diagnostics.json", table)
    listing = files(out)
    expected = {"settings.json", "diagnostics.json", "mid_state.pt", "frozen.npz",
                "frozen_view.npz", "frozen_right.npz"}
    for arm in ARMS:
        expected.add(arm+"/stats.json")
        for filename in SHARED:
            need(listing[arm+"/"+filename] == listing[ARMS[0]+"/"+filename], "prefix mismatch")
        for j in (1, 2):
            a, b = f"{arm}/change{j}.npz", f"{arm}/change{j*40}.npz"
            if j == 1 or arm in SECOND:
                expected.update((a, b))
                need(listing[a] == listing[b], "change alias")
            else:
                need(a not in listing and b not in listing, "extra change")
        for phase in PHASE.values():
            for suffix in (".npz", "_view.npz", "_right.npz"):
                expected.add(arm+"/"+phase+suffix)
    need(set(listing) == expected, "output inventory")
    need(all(sha(ROOT/key) == value for key, value in cfg["code"].items()), "code drift")
    save(out/"predictions.json", dict(config=cfg, files=listing))
    print(sha(out/"predictions.json"), flush=True)
    return table


def main(inp, out):
    need(not out.exists(), "new run")
    seed()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    gs = load_graphdeco()
    k, d, images, ok = observations(inp)
    with np.load(inp, allow_pickle=False) as a:
        support = tensor(np.stack([a["valid_"+eye][408:793, 326:1607]
                                   for eye in ("left", "right")])).bool()
    cam = cameras(k, gs)
    data = create(k, d, images[0])
    cfg = dict(camera=vars(k), method=list(ARMS), inputs=sha(inp), code=sources(),
               numpy=np.__version__, torch=torch.__version__, opencv=cv2.__version__,
               device=torch.cuda.get_device_name(), seed=62)
    run_branching(Model(k, data), data, cam, images, ok,
                  (tensor(images), tensor(ok), support), out, cfg)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("train67.py INPUT_A30_NPZ NEW_RUN")
    main(*map(Path, sys.argv[1:]))
