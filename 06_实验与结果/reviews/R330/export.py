"""无 CUDA。按观察到的增删事件重放稳定 ID，核对三个阶段与双眼图像。"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field
from common import BASE, FINAL, SAVES, SCENE, check_scene, need, sha, write
from convert import convert


def replay(directory, meta, n):
    track = directory/"trace.jsonl"
    need(sha(track) == meta["trace_sha256"], "training trace")
    live = {j: (-1, 0) for j in range(n)}
    total = n
    seen, ops, trace = [], [], []
    with track.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            i = r["i"]
            if "eye" in r:
                need(i == len(trace)+1 and len(live) == r["n"] and r["sh"] == i//1000 and
                     np.isfinite([r["loss"], r["l1"]]).all(), "frame")
                trace.append(r)
                if i in SAVES:
                    path = directory/f"lineage_{i}.npz"
                    need(sha(path) == meta["snapshots"][str(i)]["lineage"], "lineage hash")
                    with np.load(path, allow_pickle=False) as p:
                        rows = np.column_stack([p[k] for k in ("id", "parent", "born")])
                    need(np.array_equal(rows, [(k, *v) for k, v in live.items()]), "row ledger")
            elif "op" in r:
                need(i == len(trace), "phase")
                op = r["op"]
                ops.append(op)
                if "parent" in r:
                    need(r["first"] == total and all(x in live for x in r["parent"]), "parents")
                    if op == "split_children":
                        split = r["parent"]
                    for parent in r["parent"]:
                        live[total] = (parent, i)
                        total += 1
                else:
                    if op == "split_retired":
                        need(split == r["removed"]*2, "split pair order")
                    for x in r["removed"]:
                        del live[x]
            else:
                need(ops == ["cloned", "split_children", "split_retired", "pruned"]
                     and len(live) == r["after"] and i == len(trace), "event")
                seen.append(r)
                ops = []
    need(len(trace) == FINAL and seen == meta["topology"] and not ops, "trace")
    results = {k: sum(t[k] for t in seen) for k in ("cloned", "split_children", "split_retired", "pruned")}
    results.update(total_created=total, survivors=sum(key < n for key in live), final=len(live))
    before, after = trace[-2:]
    results["last_transition"] = [dict(step=r["i"], eye=r["eye"], l1=r["l1"], loss=r["loss"])
                                  for r in (before, after)]
    return results


def check_render(out, step, eye, views):
    path = out/f"render_{step}_{eye}.npy"
    raw = np.load(path, allow_pickle=False)
    need(raw.shape == (3, 385, 1281) and np.isfinite(raw).all(), "render")
    with Image.open(SCENE/f"images/{eye}.png") as im:
        diff = raw-np.asarray(im).transpose(2, 0, 1)/255.
    psnr = -10*np.log10(np.mean(diff**2))
    need(abs(views["psnr_dB"]-psnr) < 1e-4 and
         abs(views["l1"]-abs(diff).mean()) < 1e-6, "view scores")
    with Image.open(path.with_suffix(".png")) as im:
        need(np.array_equal(np.asarray(im), np.rint(255*raw.transpose(1, 2, 0))), "png")
    return sha(path)


def main(name):
    need(re.fullmatch("[a-z][a-z0-9_-]{0,20}", name), "name")
    model = BASE/name
    initial = check_scene()
    train = json.loads((model/"trained.json").read_bytes())
    reload = json.loads((model/"reloaded.json").read_bytes())
    ledger = replay(model, train, initial["geometry"]["points"])
    report = dict(train=train, reload=reload, events=ledger, phases={})
    for step in SAVES:
        rec = train["snapshots"][str(step)]
        ply = model/f"point_cloud/iteration_{step}/point_cloud.ply"
        need(rec["ply"] == sha(ply), "snapshot")
        summary = field.summary(ply)
        aux = convert(model, step)
        need(rec["n"] == summary["n"] == aux["n"], "count")
        for eye in ("left", "right"):
            aux["render_"+eye] = check_render(model, step, eye, rec["views"][eye])
            need(reload["views"][str(step)][eye]["max_abs"] <= 2.e-5, "reload")
        with np.load(model/f"field_{step}.npz", allow_pickle=False) as a:
            need(all(np.isfinite(a[k]).all() for k in a.files)
                 and (a["scale"] > 0).all() and np.allclose(np.linalg.norm(a["quat"], axis=1),
                 1., rtol=0, atol=1.e-6) and all(((a[k] >= 0) & (a[k] <= 1)).all()
                 for k in ("alpha", "gray")), "npz ranges")
            if step == 1:
                original = a["xyz"].astype(float)
                need(np.array_equal(a["id"], np.arange(len(original))), "initial order")
            else:
                keep = a["born"] == 0
                shift = np.linalg.norm(a["xyz"][keep]-original[a["id"][keep]], axis=1)
                aux["original_survivors"] = len(shift)
                if len(shift):
                    aux["original_center_shift_m"] = np.quantile(shift, [0, .5, 1]).tolist()
        report["phases"][str(step)] = dict(stats=summary, exchange=aux)
    write(model/"report.json", report)
    print(json.dumps(ledger, indent=1))
    print("verified", model/"report.json")


if __name__ == "__main__":
    main(sys.argv[1])
