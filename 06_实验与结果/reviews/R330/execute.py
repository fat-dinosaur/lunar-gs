"""按固定命令执行上游训练入口，旁路观察事件；另一进程重新构造场并渲染。"""
import argparse
import json
import math
from pathlib import Path
import re
import runpy
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge
from common import BASE, FINAL, GS, HERE, SAVES, SCENE, check_scene, need, sha, write


def command(out):
    return [str(GS/"train.py"), "-s", str(SCENE), "-m", str(out), "-r", "1",
            "--iterations", str(FINAL), "--disable_viewer", "--quiet",
            "--save_iterations", *map(str, SAVES[:-1])]


def allocation(t):
    need(t.cuda.is_available() and t.cuda.device_count() == 1, "one GPU")
    free, total = t.cuda.mem_get_info(0)
    need(free >= 2048*2**20, "insufficient free GPU memory")
    t.cuda.set_per_process_memory_fraction(840*2**20/total, device=0)
    t.cuda.reset_peak_memory_stats(0)
    print("GPU free MiB", free//2**20, "allocator ceiling MiB", 840, flush=True)


def peaks(t):
    return {"allocated": t.cuda.max_memory_allocated(), "reserved": t.cuda.max_memory_reserved()}


def shape_stats(out, step, cameras, g, render, pipe, background, reload=False):
    # 同一输入、同一顺序、逐眼调用上游。无模型修改。
    import torch
    res = {}
    for cam in cameras:
        eye = Path(cam.image_name).stem
        need(eye in ("left", "right") and eye not in res, "eye")
        pack = render(cam, g, pipe, background)
        a = pack["render"]
        gt = cam.original_image
        need(a.shape == (3, 385, 1281) and torch.isfinite(a).all().item(), "render")
        diff = a-gt
        f = out/f"render_{step}_{eye}.npy"
        im = a.detach().cpu().numpy()
        rec = dict(l1=float(diff.abs().mean()), psnr_dB=-10*math.log10(float(diff.square().mean())),
                   positive_radii=int((pack["radii"] > 0).sum()))
        if reload:
            old = np.load(f, allow_pickle=False)
            rec["max_abs"] = float(abs(im-old).max())
            need(rec["max_abs"] <= 2.e-5, "PLY rerender mismatch")
        else:
            np.save(f, im, allow_pickle=False)
            png = np.rint(im.transpose(1, 2, 0)*255).astype(np.uint8)
            Image.fromarray(png).save(f.with_suffix(".png"))
        res[eye] = rec
    need(len(res) == 2, "two cameras")
    return res


class Observer:
    def __init__(self, out, n):
        self.out = out
        self.stream = (out/"trace.jsonl").open("x", encoding="utf8", newline="\n")
        self.ids = np.arange(n, dtype=np.int64)
        self.parents = np.full(n, -1, dtype=np.int64)
        self.born = np.zeros(n, dtype=np.int64)
        self.counter = n
        self.it = 0
        self.saves = {}
        self.events = []
        self.in_progress = None
        self.eyes = {"left.png": 0, "right.png": 0}

    def record(self, data):
        self.stream.write(json.dumps(data, allow_nan=False)+"\n")
        self.stream.flush()

    def add(self, parent, kind):
        n = len(parent)
        new = np.arange(self.counter, self.counter+n, dtype=np.int64)
        self.counter += n
        self.ids = np.concatenate((self.ids, new))
        self.parents = np.concatenate((self.parents, parent))
        self.born = np.concatenate((self.born, np.full(n, self.it, np.int64)))
        self.in_progress[kind] = n
        self.record(dict(i=self.it, op=kind, first=int(self.counter-n), parent=parent.tolist()))

    def prune(self, f):
        mask = f.f_locals["mask"].detach().cpu().numpy().astype(bool)
        if f.f_back.f_code.co_name == "densify_and_split":
            n = len(self.ids)
            parents = self.ids[mask[:n]]
            self.add(np.tile(parents, int(f.f_back.f_locals["N"])), "split_children")
            kind = "split_retired"
        else:
            kind = "pruned"
        need(len(mask) == len(self.ids), "prune ordering")
        self.in_progress[kind] = int(mask.sum())
        self.record(dict(i=self.it, op=kind, removed=self.ids[mask].tolist()))
        self.ids, self.parents, self.born = (x[~mask] for x in (self.ids, self.parents, self.born))

    def report(self, f):
        loc = f.f_locals
        self.it = int(loc["iteration"])
        eye = f.f_back.f_locals["viewpoint_cam"].image_name
        self.eyes[eye] += 1
        scene = loc["scene"]
        g = scene.gaussians
        need(len(g.get_xyz) == len(self.ids) <= 180000, "capacity or provenance")
        rec = dict(i=self.it, eye=eye, n=len(self.ids), sh=g.active_sh_degree,
                   l1=float(loc["Ll1"]), loss=float(loc["loss"]))
        if self.it in SAVES or self.it % 100 == 0:
            rec["grad_norm"] = {p["name"]: float(p["params"][0].grad.norm())
                                if p["params"][0].grad is not None else None
                                for p in g.optimizer.param_groups}
            print(rec, file=sys.__stdout__, flush=True)
        if self.it in SAVES:
            np.savez(self.out/f"lineage_{self.it}.npz", id=self.ids, parent=self.parents, born=self.born)
            pipe, bg = loc["renderArgs"][:2]
            rec["views"] = shape_stats(self.out, self.it, scene.getTrainCameras(), g,
                                       loc["renderFunc"], pipe, bg)
            self.saves[self.it] = rec
        self.record(rec)

    def watch(self, f, event, arg):
        if event not in ("call", "return"):
            return
        name = f.f_code.co_name
        if name == "training_report" and event == "call":
            self.report(f)
        elif name == "densify_and_prune":
            if event == "call":
                self.in_progress = dict(i=self.it, before=len(self.ids))
            else:
                row = self.in_progress
                row["after"] = len(self.ids)
                need(row["after"] == len(f.f_locals["self"].get_xyz)
                     and row["before"]+row["cloned"]+row["split_children"]-row["split_retired"]
                     -row["pruned"] == row["after"], "topology ledger")
                self.events.append(row)
                self.record(row)
                self.in_progress = None
        elif name == "densify_and_clone" and event == "return":
            sel = f.f_locals["selected_pts_mask"].detach().cpu().numpy()
            self.add(self.ids[sel], "cloned")
        elif name == "prune_points" and event == "call":
            self.prune(f)


def train_upstream(train, out, n):
    t = train.torch
    out.mkdir()
    obs = Observer(out, n)
    sys.argv = command(out)
    prior = sys.stdout
    start = time.perf_counter()
    sys.setprofile(obs.watch)
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.setprofile(None)
        sys.stdout = prior
        obs.stream.close()
    t.cuda.synchronize()
    need(obs.it == FINAL and tuple(obs.saves) == SAVES and
         [e["i"] for e in obs.events] == list(range(600, FINAL, 100)), "iterations")
    for step, rec in obs.saves.items():
        rec["ply"] = sha(out/f"point_cloud/iteration_{step}/point_cloud.ply")
        rec["lineage"] = sha(out/f"lineage_{step}.npz")
    result = dict(snapshots=obs.saves, topology=obs.events, seconds=time.perf_counter()-start,
                  peak_bytes=peaks(t), eye_counts=obs.eyes, trace_sha256=sha(out/"trace.jsonl"))
    write(out/"trained.json", result)
    print("training done", result["seconds"], result["peak_bytes"])


def reload_upstream(train, out):
    t = train.torch
    original = json.loads((out/"trained.json").read_bytes())
    parser = argparse.ArgumentParser()
    mp = train.ModelParams(parser)
    pp = train.PipelineParams(parser)
    args = parser.parse_args(command(out)[1:7])
    bg = t.zeros(3, device="cuda")
    results = {}
    with t.no_grad():
        for step in SAVES:
            meta = original["snapshots"][str(step)]
            path = out/f"point_cloud/iteration_{step}/point_cloud.ply"
            need(sha(path) == meta["ply"], "saved PLY")
            g = train.GaussianModel(3)
            s = train.Scene(mp.extract(args), g, load_iteration=step, shuffle=False)
            need(g.active_sh_degree == 3 and len(g.get_xyz) == meta["n"], "load")
            need((g.get_features[:, (meta["sh"]+1)**2:] == 0).all().item(), "unused SH")
            g.active_sh_degree = meta["sh"]
            results[step] = shape_stats(out, step, s.getTrainCameras(), g, train.render,
                                        pp.extract(args), bg, reload=True)
            del g, s
    write(out/"reloaded.json", dict(views=results, peak_bytes=peaks(t)))
    print(results)


def main(stage, name):
    need(re.fullmatch("[a-z][a-z0-9_-]{0,20}", name), "run name")
    out = BASE/name
    meta = check_scene()
    need(meta == json.loads((HERE/"scene.json").read_bytes()), "sealed scene")
    pre = json.loads((HERE/"preflight.json").read_bytes())
    need(sha(SCENE/"sparse/0/points3D.ply") == pre["initial_ply"], "stale PLY")
    need(stage == "reload" or not out.exists(), "fresh run required")
    train = bridge.bind()
    allocation(train.torch)
    try:
        if stage == "train":
            train_upstream(train, out, meta["geometry"]["points"])
        else:
            reload_upstream(train, out)
    finally:
        train.network_gui.listener.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
