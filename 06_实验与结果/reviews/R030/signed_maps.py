"""R030 授权数据入口。只取锁定的 Git 对象与 219 对回执、地图文件。"""
import csv
import io
import json
import math
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from pairs import METHODS, require
from public_api import KEYS, encode, parse, sha, verify

REV = "599dc1194a350ab30783f62604551a3e362f438e"
EXPECTED = "6e162137b907053e91e4dad8d4b1df56ec9ef40c3c13faeb97c1b3c5cd1b16f7"
PACKAGE = "06_实验与结果/replication/E008_predictions"
GEOMETRY = "04_月球数据/lunokhod_sites"
HERE = Path(__file__).resolve().parent
MASKS = ({"common", "fixed"} | {k+"_inside" for k in METHODS[1:]} |
         {k+suffix for k in METHODS[2:] for suffix in ("_usable", "_valid")})
NAMES = (MASKS | set(METHODS) | {k+"_coverage" for k in METHODS[2:]} |
         {"gap", "peak", "slopes", "raw", "plane_offset_es", "residual_init_m"})


def git_bytes(paths):
    request = "".join(f"{REV}:{path}\n" for path in paths)
    raw = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "--batch"],
                                  input=request.encode(), cwd=HERE)
    stream = io.BytesIO(raw)
    for path in paths:
        header = stream.readline().split()
        require(len(header) == 3 and header[1] == b"blob", "缺少公开对象 "+path)
        n = int(header[2])
        data = stream.read(n)
        require(len(data) == n and stream.read(1) == b"\n", "对象长度")
        yield data
    require(not stream.read(1), "对象尾部")


def geo_check(receipts, beams, edges):
    names = ("centers", "points", "edges")
    data = dict(zip(names, git_bytes([f"{GEOMETRY}/{n}.csv" for n in names]), strict=True))
    centers, points, design = [list(csv.DictReader(io.StringIO(d.decode("utf-8-sig"))))
                               for d in data.values()]
    by_site, xy, baselines = {}, {}, {}
    for r, obj in zip(centers, receipts.values(), strict=True):
        st = obj["binding"]["position"]
        site = st["site"]
        require(site == r["site"] and st["point_keys"] == r["point_keys"].split("|")
                and all(st[k] == int(r[k]) for k in ("orbit", "frames", "same_edges"))
                and st["lon_E"] == float(r["lon_e_deg"]) and st["lat_N"] == float(r["lat_n_deg"]),
                "站点几何")
        by_site[site] = st
        baselines.update({(e["key_a"], e["key_b"]): e["baseline_m"] for e in obj["same_edges"]})
    max_es = max_old = max_base = 0.
    spots = (s for r in receipts.values() for s in r["spots"])
    for r, s, b in zip(points, spots, beams, strict=True):
        lon, lat = float(r["lon_e_deg"]), float(r["lat_n_deg"])
        require((b.site, b.key, b.orbit, b.frame, b.spot) ==
                (r["site"], r["key"], int(r["orbit"]), int(r["record"]), int(r["spot"])) and
                (s["lon_E"], s["lat_N"]) == (lon, lat), "束几何")
        st = by_site[b.site]
        # 读出网格按站心等距圆柱投影，选址表的球面切向偏移只用于差异诊断。
        p = (1737400*math.radians((lon-st["lon_E"]+180)%360-180)*math.cos(math.radians(st["lat_N"])),
             1737400*math.radians(st["lat_N"]-lat))
        max_es = max(max_es, math.dist(b.es, p))
        max_old = max(max_old, math.dist(b.es, (float(r["east_m"]), float(r["south_m"]))))
        xy[b.key] = b.es
    same = (r for r in design if r["kind"] == "same")
    for e, r in zip(edges, same, strict=True):
        st = by_site[r["site"]]
        require((e.a, e.b, e.bin15, e.inv_weight) ==
                (r["key_a"], r["key_b"], int(r["bin15"]), int(r["inv_weight"]))
                and int(r["orbit"]) == st["orbit"] and e.a in st["point_keys"]
                and e.b in st["point_keys"] and int(r["delta_record"]) == 0, "边序或权重")
        max_base = max(max_base, abs(math.dist(xy[e.a], xy[e.b])-baselines[e.a, e.b]))
    require(max_es <= 1.e-8 and max_base <= 1.e-8, "站心投影或基线")
    return dict(geometry_sha256={k: sha(v) for k, v in data.items()}, max_es_m=max_es,
                max_site_selection_shift_m=max_old, max_baseline_m=max_base)


def public():
    manifest, *parts = git_bytes([f"{PACKAGE}/{k}.json" for k in ("prediction", *KEYS)])
    index = verify(manifest, EXPECTED)
    data = dict(zip(KEYS, parts, strict=True))
    beams, edges = parse(manifest, data, EXPECTED)
    receipts = {k: json.loads(v) for k, v in data.items()}
    audit = dict(revision=REV, prediction_sha256=EXPECTED, job_sha256=index["job_sha256"],
                 freeze_sha256=index["job"]["freeze_sha256"], receipts=len(receipts),
                 **geo_check(receipts, beams, edges))
    return receipts, beams, edges, audit


def map_bytes(root, key, receipt):
    require(key in KEYS, "非登记站")
    folder = root/"local"/"external"/"E008"/"image_run"/"out"/key

    def read(name, limit):
        path = folder/name
        require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size < limit,
                "文件重定向或过大")
        return path.read_bytes()

    require(read("receipt.json", 2_000_000) == encode(receipt), "本地与公开回执不一致 "+key)
    raw = read("maps.npz", 12_000_000)
    spec = receipt["files"]["maps.npz"]
    require(sha(raw) == spec["sha256"], "地图字节 "+key)
    return unpack(raw, spec["arrays"], receipt["result"])


def unpack(raw, hashes, result):
    names = NAMES if result["status"] == "ok" else set()
    require(set(hashes) == names, "签名成员")
    with ZipFile(io.BytesIO(raw)) as f:
        files = f.infolist()
        require(len(files) == len(names) and {item.filename for item in files} ==
                {n+".npy" for n in names} and sum(item.file_size for item in files) < 12_000_000,
                "地图成员")
    shapes = dict(plane_offset_es=(3,), slopes=(2, 129, 129, 2))
    arrays = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        for name in sorted(names):
            a = np.ascontiguousarray(archive[name])
            require(a.shape == shapes.get(name, (129, 129)) and
                    a.dtype.kind == ("b" if name in MASKS else "f"), "数组形状或类型 "+name)
            require(sha(encode([a.dtype.str, list(a.shape)])+a.tobytes()) == hashes[name],
                    "数组签名 "+name)
            arrays[name] = a
    if arrays:
        check_common(arrays, result["counts"])
    return arrays


def check_common(arrays, counts):
    good = np.isfinite(arrays["stereo"])
    require(np.isfinite(arrays["plane"]).all(), "平面非有限")
    rebuilt = good.copy()
    check = dict(stereo=int(good.sum()))
    for k in METHODS[1:]:
        require(np.array_equal(good, np.isfinite(arrays[k])), "网格支持不同")
        inside = arrays[k+"_inside"]
        check[k+"_inside"] = int(inside.sum())
        rebuilt &= inside
        if k in METHODS[2:]:
            usable = arrays[k+"_usable"]
            require(np.array_equal(arrays[k+"_valid"], arrays["gs_valid"]) and
                    not (usable & ~arrays["gs_valid"]).any(), "更新域")
            check[k] = int(usable.sum())
            rebuilt &= usable
    fixed = good & arrays["gs_valid"]
    check.update(fixed=int(fixed.sum()), common=int(rebuilt.sum()))
    require(np.array_equal(fixed, arrays["fixed"]) and np.array_equal(rebuilt, arrays["common"])
            and check == counts, "共同域或计数")
