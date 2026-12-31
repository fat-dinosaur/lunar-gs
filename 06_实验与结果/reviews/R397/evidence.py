"""R397 只读入口。不导入原审计、驱动或训练程序。"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = HERE.parents[1]/"records"
PRIOR = HERE.parent/"R396"
CODE = ROOT/"05_算法代码/ellipsoid_gs"
sys.path[:0] = [str(CODE), str(HERE.parent/"R389")]
ARMS = ("keep", "guard", "ncc", "joint", "flat", "front", "color", "ncc_raw")
KEYS = ("xyz", "scale", "quat", "alpha", "gray", "id", "parent", "born")
PINS = ("0851be7d64e277e31f8ca04f1bc6e179005f9c98262a3a7e63a5b8ef85a5102d",
        "05b0ec6a8ec423148cfe7510c2bce6dac39e29706a34546167b0933c89f8d8d2",
        "56ac7b7bc014bdb67964955a22e64805c167d429fe30c6109badee478f2e6b42")
START = perf_counter()


def need(value, why):
    if not value:
        raise ValueError(why)


def check():
    elapsed = perf_counter()-START
    peak = psutil.Process().memory_info().peak_wset
    need(peak < 1.8*2**30 and elapsed < 1500, "resource")
    return dict(seconds=round(elapsed, 4), peak_MiB=round(peak/2**20, 3))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def put(p, obj):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def arrays(path, names):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in names}


def image(p):
    return arrays(p, ["image"])["image"]


def integrity(lock, upstream, photo):
    paths = PRIOR/"selection.json", PRIOR/"failure.json", REC/"E079/candidates.json"
    need(tuple(map(sha, paths)) == PINS, "public pins")
    sel, failed, receipt = map(load, paths)
    need(receipt["selection"] == failed["selection"] == PINS[0] and
         receipt["failure_sha256"] == PINS[1] and not receipt["training_allowed"] and
         not receipt["allow_after_native_check"] and not receipt["roles"] and
         receipt["max_abs_error"] is None and receipt["sparse_equal"] is None and
         failed["frames"][1] == ["birth79.py", 139], "failure")
    cfg = sel["config"]
    need(tuple(cfg["methods"]) == ARMS, "roles")
    names = {"source.npz", "anchors.json"} | {f"bank/{i:03d}.npz" for i in range(128)}
    names.update(f"{a}/{b}" for a in ARMS for b in ("prediction.npz", "state.npz", "trace.json"))
    need(set(sel["files"]) == names and len(names) == 154, "selection layout")
    extras = {f"{a}/{b}" for a in ARMS[:3] for b in ("cpu.npz", "counterfactual.json")}
    need(set(failed["files"]) == names | extras | {"selection.json"}, "abort layout")
    files = dict(failed["files"], **{"failure.json": PINS[1]})
    need(all(files[t] == d for t, d in sel["files"].items()) and files["selection.json"] == PINS[0],
         "nested seal")
    actual = {p.relative_to(lock).as_posix() for p in lock.rglob("*") if p.is_file()}
    need(actual == set(files) and len(files) == 162, "inventory")
    for name, h in files.items():
        p = lock/name
        need(p.resolve().is_relative_to(lock.resolve()) and sha(p) == h, "sealed file")
    need(all(sha(ROOT/key) == h for key, h in cfg["code"].items()), "code lock")
    raw = load(REC/"E073/predictions.json")["files"]
    pins = {"base.npz": "adaptive/final.npz", "base_view.npz": "adaptive/final_view.npz",
            "base_right.npz": "adaptive/final_right.npz", "camera.json": "settings.json"}
    need(set(cfg["source"]) == set(pins) and all(
        sha(upstream/name) == cfg["source"][name] == raw["zer/"+src]
        for name, src in pins.items()), "upstream")
    need(sha(photo) == cfg["photo"] == load(REC/"E073/starts.json")["source"], "photo")
    need(load(upstream/"camera.json")["camera"] == cfg["camera"], "camera")
    return dict(selection=len(names), abort_files=len(extras), total=len(files),
                source=len(pins), code=len(cfg["code"]), photo_hash=True, pins=PINS)


@dataclass
class Data:
    lock: Path
    src: Path
    photo: Path
    out: Path

    def __post_init__(self):
        self.seal = integrity(self.lock, self.src, self.photo)
        from field import Rig
        self.k = Rig(**load(self.src/"camera.json")["camera"])
        self.old = arrays(self.src/"base.npz", KEYS)
        self.base = image(self.lock/"source.npz")
        self.n = len(self.old["id"])
        need(self.n == 13580 and self.base.shape == (2, 385, 1281), "source")
        self.out.mkdir(parents=True, exist_ok=True)
        check()

    def fixed(self, role):
        folder = self.lock/role
        dst = arrays(folder/"state.npz", KEYS)
        rows = sorted([r for r in load(folder/"trace.json") if r["reason"] == "birth"],
                      key=lambda r: r["order"])
        for key, origin in self.old.items():
            need(len(dst[key]) == self.n+len(rows) and dst[key].dtype == origin.dtype and
                 dst[key][:self.n].tobytes() == origin.tobytes(), "old prefix")
        for i, row in enumerate(rows, self.n):
            need(row["order"] == i-self.n and dst["born"][i] == 121 and dst["parent"][i] == -1 and
                 dst["id"][i] == self.old["id"].max()+1+row["order"], "identity")
            name = f"bank/{row['anchor']:03d}.npz"
            bank = arrays(self.lock/name, ("xyz", "scale", "quat", "joint", "ds", "size"))
            t = row["slot"]
            for key in KEYS[:3]:
                need(bank[key][t].tobytes() == dst[key][i].tobytes(), "geometry")
            need(np.array_equal(bank["joint"][t], [row[k] for k in ("gain", "alpha", "gray")])
                 and all(float(dst[key][i]) == row[key] for key in ("alpha", "gray"))
                 and row["d"] == bank["ds"][t] and row["size"] == bank["size"][t], "material")
        return dst, rows, image(folder/"prediction.npz")


def open_data():
    return Data(*(Path(arg) for arg in sys.argv[1:4]), ROOT/"local/R397")


if __name__ == "__main__":
    d = open_data()
    print(d.seal)
    print({k: str(v.dtype) for k, v in d.old.items()})
    for role in ARMS:
        field, rows, pred = d.fixed(role)
        print(role, len(rows), int((pred != d.base).sum()))
    print(check())
