"""仅对 R380 冻结输出做身份和量纲算术核对。无源目录、无渲染。"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def checked(folder, file, digest):
    path = folder/file
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("output digest")
    return np.load(path, allow_pickle=False)


def excess(scale):
    log = np.log(scale.astype(float))
    return np.maximum(0., np.maximum(-11-log, log+1.5)).max(1)


def check(root):
    rows = json.loads((root/"results.json").read_text(encoding="utf8"))["arms"]
    ref = rows["keep"]
    with checked(root/"keep", "joint.npz", ref["results"]["joint"]["sha256"]) as f:
        old = excess(f["scale"])
        ids = f["id"]
    with checked(root/"keep", "proof.npz", ref["proof_sha256"]) as f:
        before = (f["joint_share"] >= .5).all(1)
    report = {}
    for arm, row in rows.items():
        folder = root/arm
        out = {}
        with checked(folder, "proof.npz", row["proof_sha256"]) as f:
            lost_stable = before & (f["stable_share"] < .5).any(1)
            for name, stats in row["results"].items():
                with checked(folder, name+".npz", stats["sha256"]) as field:
                    if not np.array_equal(field["id"], ids):
                        raise ValueError("identity")
                    over = excess(field["scale"])
                selected = np.zeros(len(ids), bool)
                selected[f["index"][f[name]]] = True
                share = f[name+"_share"]
                loss = before & (share < .5).any(1)
                if (loss & selected).any() or loss.sum() != stats["lost"]:
                    raise ValueError("loss")
                if (over > 0).sum() != stats["physical_outside"][1]:
                    raise ValueError("physical bound")
                out[name] = dict(new_outside=int(((old == 0) & (over > 0)).sum()),
                                 recovered=int(((old > 0) & (over == 0)).sum()),
                                 moved_outside=int(((over > 0) & selected).sum()),
                                 max_log_excess=float(over.max()),
                                 lost_added=int((loss & ~lost_stable).sum()),
                                 lost_saved=int((lost_stable & ~loss).sum()),
                                 min_gate_distance=float(abs(share-.5).min()))
        report[arm] = out
    return report


if __name__ == "__main__":
    name = sys.argv[1]
    if not name.isascii() or not name.isalnum():
        raise SystemExit("run name")
    print(json.dumps(check(Path(__file__).resolve().parents[3]/"local"/name),
                     indent=2, allow_nan=False))
