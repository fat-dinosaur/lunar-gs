"""R1 输入核验。冻结成像器只用于重建输入，原评分器与续跑逻辑均不导入。"""
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sys
from typing import NamedTuple

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"  # 仅限当前进程，在 NumPy 导入前设置

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = ROOT / "local/E001-R1"
ARCHIVE = ROOT / "06_实验与结果/records/E001"
PROTOCOL = ROOT / "06_实验与结果/protocols/E001.json"
SRC = ROOT / "05_算法代码/src"
sys.path.insert(0, str(SRC))

MANIFEST_SHA = "82510f27384ffa49b25fbaeb27b3ce474a7532c39685c0ce8927038c25b8c141"
# E001 v1 原始随机流，键排序不影响编号。不得根据当前 JSON 插入顺序重新编号。
STREAM = {"narrow": 0, "wide": 1, "four": 2, "eight": 3}
GRIDS = ("mean_m", "median_m", "mode_m", "spread_m", "opacity")
OUTPUTS = (*GRIDS, "fitted")


class Case(NamedTuple):
    texture: int
    views: str
    diameter_m: int
    kind: str
    init: int

    @property
    def tag(self):
        return f"t{self.texture}_{self.views}_d{self.diameter_m}_{self.kind}_f{self.init}"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def index_unique(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        require(k not in out, f"重复键 {k}")
        out[k] = row
    return out


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def csv_bytes(rows, precision=12):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        require(r.keys() == rows[0].keys(), "表头不一致")
        writer.writerow({k: format(v, f".{precision}g") if isinstance(v, float) else v
                         for k, v in r.items()})
    return out.getvalue().encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_sha(x):
    a = np.ascontiguousarray(x)
    return sha(json_bytes([a.dtype.str, a.shape]) + a.tobytes())


def load_design():
    data = (ARCHIVE / "manifest.json").read_bytes()
    require(sha(data) == MANIFEST_SHA, "旧清单变化")
    manifest = json.loads(data)
    for base, part in ((ROOT, "inputs"), (ARCHIVE, "outputs")):
        for name, expected in manifest[part].items():
            require(sha((base / name).read_bytes()) == expected, f"旧档散列不符 {name}")
    cfg = json.loads(PROTOCOL.read_bytes())
    run = manifest["run"]
    files = {p: sha((SRC / "lunargs" / p).read_bytes())
             for p in ("scene.py", "series.py", "splat.py")}
    payload = dict(cfg=cfg, files=files, device=run["device"], torch=run["torch"],
                   numpy=manifest["environment"]["numpy"])
    require(sha(json_bytes(payload)) == run["cache_signature"], "无法重建旧缓存签名")
    return cfg, run


def plan(cfg):
    require(cfg["views"].keys() == STREAM.keys(), "未知视图或视图缺失")
    cases = []
    for label, view, d, kind in itertools.product(
            cfg["roles"]["evaluation"], sorted(STREAM, key=STREAM.get),
            cfg["diameter_m"], cfg["kinds"]):
        repeat = view in cfg["repeats_for"] and d == cfg["repeat_diameter_m"]
        for init in cfg["fits"] if repeat else cfg["fits"][:1]:
            cases.append(Case(int(label.removeprefix("texture-")), view, d, kind, init))
    return index_unique(cases, lambda c: c.tag)


def scenes(cfg, case):
    from lunargs.scene import Patch

    t, v, d, k, _ = case
    patch = Patch.make(cfg, t, d)
    angles = cfg["views"][v]
    seed = np.random.SeedSequence([t, d, STREAM[v], 123])
    raw = patch.image_stack(k, angles, noise_sd=cfg["noise_sd"], noise_seed=seed)
    return patch, np.clip(raw, 0, 1).astype("<f4")


def input_stamp(cfg, c, images, legacy):
    # legacy 已绑定训练代码、配置与训练端版本。R1 再绑定算法版本、视图号、键与实际图像。
    raw = array_sha(images)
    key = dict(schema="E001-R1", case=c.tag, legacy=legacy, streams=STREAM,
               angles=cfg["views"][c.views], images_sha256=raw)
    return dict(images_sha256=raw, input_signature=sha(json_bytes(key)))


def verify_fit(cfg, c, legacy, images, data, pinned=None):
    """旧档没有逐例承诺。先验证图像，再与已发布 R1 逐例摘要交叉核对。"""
    tag = c.tag
    require(str(data["case"]) == tag, f"{tag} 案例号不符")
    require(str(data["signature"]) == legacy, f"{tag} 旧签名不符")
    stamp = input_stamp(cfg, c, images, legacy)
    require(array_sha(data["images"]) == stamp["images_sha256"], f"{tag} 输入图像不符")
    for key in OUTPUTS:
        a = data[key]
        shape = images.shape if key == "fitted" else images.shape[1:]
        require(a.dtype == np.dtype("<f4") and a.shape == shape, f"{tag} 数组规格错误 {key}")
    stamp["outputs_sha256"] = sha(json_bytes({k: array_sha(data[k]) for k in OUTPUTS}))
    if pinned is not None:
        for k, x in stamp.items():
            require(x == pinned[k], f"{tag} R1 复用前核对失败 {k}")
    return stamp


def pinned_rows():
    path = HERE / "cases.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf8", newline="") as stream:
        return index_unique(csv.DictReader(stream), lambda r: r["case"])


def read_fit(path, cfg, c, run, images, pinned):
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), f"{c.tag} 重复 NPZ 字段")
        data = {k: f[k] for k in f.files}
    stamp = verify_fit(cfg, c, run["cache_signature"], images, data,
                       None if pinned is None else pinned[c.tag])
    return data, stamp


def save(name, data):
    """只写本树 local/。有版本化快照时按字节检查，绝不更新已发布文件。"""
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / name).write_bytes(data)
    snapshot = HERE / name
    if snapshot.is_file():
        require(snapshot.read_bytes() == data, f"R1 快照不同 {name}")
