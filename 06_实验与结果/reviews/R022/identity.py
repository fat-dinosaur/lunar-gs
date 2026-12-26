"""只读封存对象。路径来自固定模板，不解析资产文件或载入项目代码。"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLISH = "06_实验与结果/replication/E007_predictions"
STAGE = "local/external/E007/image_run"
POSITION = "04_月球数据/lalt_orbit/track_windows.csv"
ROSTER_SHA = "f16b15aecea0ec26d6bba1ae89506db544d64200007f96ea3db3ed733292ae1f"
VIEWS = ("M1115627847LC", "M1115656261LC")
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
DOMAINS = ("common", "fixed")
KEYS = tuple(f"{i:03}" for i in range(1, 155))
REVIEWED = {
    "predict_track": "ac74e3572a0423d5d402f8e15fada85c6b6318c04aeebab04d9ff6370ba8ee81",
    "storage": "613256bab6a86dd9d6dd8e90a9f42c36d63cdbff7556b4d38eba4afb43a640d8",
    "prediction_stage": "30664b3199a4eab88a63063d3c1bd2d10b8dfd6fd5b8eefe0bb661e0e020bb2c",
    "sensor": "451fce5937fc971744e28ad11ef8d0dbbf90aa05fb8f17eb5336f7bf3e23ae32",
    "guarded": "463a8b04694da419015bd0e5079f9c8ada6b1c53f84753e34a9f829fdd35c1d6",
    "support_checks": "320cff8b8c8201eb4a1e0774de270cdb72cec6a8257f34ee9ff12931e13b0d96",
    "model": "3f30eee97e3c5cbdb9e142a49dd1d1096c69799619429ec1d7efed5d44bb4b4f",
    "footprints": "f27734ea9895f7bad3a34a14d35d7dd5b857ad87df638c7f0c19d0b9d4dbd9f9",
}
PIN = {"05_算法代码/external/"+k+".py": v for k, v in REVIEWED.items()}
PIN["05_算法代码/wide_stereo/geometry.py"] = "daf62ba87983e95623e6e32711411f96439f871494599a84ada3dd2d03096963"
PIN[POSITION] = ROSTER_SHA
GROUPS = {
    "04_月球数据/lalt_images": "products.json",
    "04_月球数据/orbit": "pushbroom.py scenes.csv",
    "04_月球数据/lalt_orbit": "runtime.py acquire.py plan.json inputs.csv track_windows.csv",
    "04_月球数据/wide_ties": "wide_match.py wide_rays.py",
    "04_月球数据/wide_transfer": "wide_coarse.py plan.json",
    "04_月球数据/laser_support": "laser_support.py laser_kernels.py",
    "05_算法代码/wide_stereo": "directions.py dense.py geometry.py strips.py sweep.py",
    "05_算法代码/relief_update": "__init__.py relief_update.py",
    "05_算法代码/relief_inverse": "__init__.py relief_inverse.py",
    "05_算法代码/external": " ".join(k+".py" for k in (*REVIEWED, "witness")),
}
SOURCES = {d+"/"+f for d, names in GROUPS.items() for f in names.split()} | {"06_实验与结果/protocols/E007.json"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(s, length=64):
    require(type(s) is str and re.fullmatch("[0-9a-f]{"+str(length)+"}", s), "摘要或提交格式")
    return s


def encode(x):
    return (json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)+"\n").encode()


def decode(blob):
    def unique(entries):
        require(len(entries) == len(dict(entries)), "重复 JSON 键")
        return dict(entries)
    result = json.loads(blob.decode(), object_pairs_hook=unique)
    require(encode(result) == blob, "JSON 非规范编码")
    return result


def roster(raw):
    lf = raw.replace(b"\r\n", b"\n")
    require(sha(lf) == ROSTER_SHA, "公开清单")
    data = list(csv.DictReader(io.StringIO(lf.decode())))
    intervals = [("20080312", 47475, 53), ("20080629", 70366, 53), ("20080326", 16923, 48)]
    order = [(d, str(i)) for d, first, n in intervals for i in range(first, first+n)]
    require([(r["date"], r["row"]) for r in data] == order, "轨段或顺序")
    return [({k: r[k] for k in ("date", "row", "utc", "lon_E", "lat_N")},
             [round(float(r["line_"+v]))-200 for v in VIEWS]) for r in data]


def check_job(job):
    require(set(job) == {"freeze_sha256", "prediction", "assets"}, "任务角色")
    digest(job["freeze_sha256"])
    src, assets = job["prediction"], job["assets"]
    require(src.keys() == SOURCES and all(src[k] == h for k, h in PIN.items()), "源码集或公开源码版本")
    for val in [*src.values(), *assets.values()]:
        digest(val)
    images = {"local/lalt_images/"+v+".IMG" for v in VIEWS}
    require(images <= assets.keys() and len(assets) == len({p.casefold() for p in assets}) == 19,
            "资产数或双景声明")
    for p in assets.keys()-images:
        require(re.fullmatch(r"local/(lalt_orbit|orbit)/[a-zA-Z0-9_-][a-zA-Z0-9._+-]*", p)
                and not p.endswith(".") and not p.lower().endswith((".img", ".npz", ".csv", ".py")),
                "资产路径或角色")
    return sha(encode(job))


def binding(seq, pos, job):
    return dict(id="E007", stage="image-only", role="evaluation", sequence=seq, position=pos,
                job_sha256=job, frame="MOON_ME_DE421", reference_radius_m=1737400, shape=[97, 97],
                axes=["south", "east"], step_m=2, height_unit="m", methods=list(METHODS), masks=list(DOMAINS))


def ledger(blob, expected, revision, rows):
    digest(revision, 40)
    require(sha(blob) == digest(expected), "外部预测摘要不合")
    root = decode(blob)
    require(set(root) == {"job", "environment", "records"}, "索引角色")
    env = root["environment"]
    require(env.keys() == {"python", "platform", "numpy", "scipy", "torch"}
            and all(type(v) is str and v for v in env.values()), "环境记录")
    job = check_job(root["job"])
    records = root["records"]
    require(type(records) is list and len(records) == len(rows) == len(KEYS), "固定分母")
    for i, (rec, (pos, _)) in enumerate(zip(records, rows), 1):
        require(set(rec) == {"binding", "receipt_sha256", "masks", "status"}
                and encode(rec["binding"]) == encode(binding(i, pos, job)), f"{i:03} 角色/顺序/绑定")
        digest(rec["receipt_sha256"])
    require(len({r["receipt_sha256"] for r in records}) == len(KEYS), "重复回执")
    return dict(study="E007", n=len(rows), revision=revision, prediction_sha256=expected,
                freeze_sha256=root["job"]["freeze_sha256"], job_sha256=job, environment=env,
                roster_sha256=ROSTER_SHA), records


def receipt(blob, key, rec):
    require(sha(blob) == rec["receipt_sha256"], "回执字节变动")
    r = decode(blob)
    require(set(r) == {"key", "signature", "result", "maps"} and r["key"] == key and
            r["signature"] == sha(encode(rec["binding"])), "回执身份")
    result, names = r["result"], r["maps"]
    require(result["status"] == rec["status"] and isinstance(names, dict)
            and (result["status"] == "ok") == bool(names), "回执状态")
    require(rec["masks"] == {m: names.get(m) for m in DOMAINS}, "域承诺")
    return result, names


def array_id(a):
    h = hashlib.sha256(encode([a.dtype.str, list(a.shape)]))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def schema():
    names = dict.fromkeys((*METHODS, "raw", "peak", "gap", "residual_init_m"), ((97, 97), "<f8"))
    names.update(plane_offset_es=((3,), "<f8"), slopes=((2, 97, 97, 2), "<f8"), images=((2, 97, 97), "<f4"))
    for k in METHODS[2:]:
        names[k+"_coverage"] = ((97, 97), "<f4")
    flags = [m+"_inside" for m in METHODS[1:]]
    flags.extend(m+"_"+s for m in METHODS[2:] for s in ("valid", "usable"))
    return names | dict.fromkeys([*DOMAINS, *flags], ((97, 97), "|b1"))


def arrays(blob, names):
    spec = schema() if names else {}
    require(names.keys() == spec.keys(), "地图角色集合")
    out = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        require(sorted(archive.namelist()) == sorted(k+".npy" for k in spec), "NPZ 重复、缺项或多项")
        for k, (shape, dtype) in spec.items():
            nbytes = math.prod(shape)*np.dtype(dtype).itemsize
            entry = archive.getinfo(k+".npy")
            require(nbytes < entry.file_size <= nbytes+4096, k+" 非预期文件大小")
            fp = io.BytesIO(archive.read(entry))
            # 先核查 NPY 头再解释数据，避免按任意形状分配内存。
            require(np.lib.format.read_magic(fp) == (1, 0), k+" NPY 版本")
            dims, fortran, actual = np.lib.format.read_array_header_1_0(fp)
            require(dims == shape and actual.str == dtype and not actual.hasobject, k+" 类型或维度")
            raw = fp.read()
            require(len(raw) == nbytes and (dtype != "|b1" or np.frombuffer(raw, "u1").max() <= 1),
                    k+" 数据长度或布尔值")
            a = np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran else "C")
            require(array_id(a) == names[k] and not np.isinf(a).any(), k+" 数组摘要或无穷值")
            out[k] = a
    return out


class Sources:
    """只允许读取固定相对路径。禁止符号链接、联接点和替换提交。"""
    def __init__(self, stage, published, revision):
        self.revision = digest(revision, 40)
        self.root = published.absolute().parents[2]
        require(published.absolute() == self.root/PUBLISH and stage.absolute() == self.root/STAGE,
                "非约定目录")
        self.root = self.root.resolve(strict=True)
        require(self.git("rev-parse", "--show-toplevel").decode().strip() == self.root.as_posix(),
                "发布仓库根")
        require(self.git("cat-file", "-t", revision).strip() == b"commit", "非提交对象")
        spec = PUBLISH+"/prediction.json"
        changed = self.git("diff-tree", "--root", "-m", "--no-commit-id", "--name-only", "-r", "-z",
                           revision, "--", spec)
        require(spec.encode() in changed.split(b"\0"), "修订号未发布预测索引")
        names = self.git("ls-tree", "-z", "--name-only", revision+":"+PUBLISH).decode().split("\0")[:-1]
        numbered = {n for n in names if re.fullmatch(r"\d+\.json", n)}
        require(numbered == {k+".json" for k in KEYS}, "提交中的编号集合")

    def git(self, *args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=self.root)

    def disk(self, rel):
        p = self.root
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts, "越界相对路径")
        for part in Path(rel).parts:
            p /= part
            require(not p.is_symlink() and not p.is_junction(), "链接路径")
        require(p.is_file() and p.stat().st_nlink == 1, "文件不存在或存在硬链接")
        return p.read_bytes()

    def index(self):
        return roster(self.disk(POSITION))

    def sealed(self, name):
        require(name == "prediction.json" or name in {k+".json" for k in KEYS}, "非授权封存对象")
        data = self.disk(PUBLISH+"/"+name)
        require(data == self.disk(STAGE+"/out/sealed/"+name)
                == self.git("cat-file", "blob", self.revision+":"+PUBLISH+"/"+name), name+" 封存副本不同")
        if name != "prediction.json":
            require(data == self.disk(STAGE+"/out/"+name[:3]+"/receipt.json"), name+" 暂存回执不同")
        return data

    def maps(self, key):
        require(key in KEYS, "非授权编号")
        return self.disk(STAGE+"/out/"+key+"/maps.npz")
