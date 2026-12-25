"""只读 2f3419d 的预测承诺、回执与主仓指定的 154 个预测包。"""
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
from disk import check, disk

HERE = Path(__file__).resolve().parent
REV = "2f3419d64e4a2b4d925a99db2ce43908535dd5bd"
HASH = "62c32b922930398d20e75cfb682d4601bddc39b67a5e05e0094eef98f75409b0"
PUB = "06_实验与结果/replication/E007_predictions"
OUT = "local/external/E007/image_run/out"
TRACKS = {"20080312": (47475, 53), "20080629": (70366, 53), "20080326": (16923, 48)}
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
OTHERS = ("inverse", "stereo", "prior", "joint", "plane")
KEYS = tuple(f"{i:03d}" for i in range(1, 155))


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def public():
    names = ("prediction", *KEYS)
    request = "".join(f"{REV}:{PUB}/{k}.json\n" for k in names)
    raw = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "--batch"],
                                  input=request.encode(), cwd=HERE)
    stream = io.BytesIO(raw)
    result = {}
    for k in names:
        _, kind, n = stream.readline().split()
        check(kind == b"blob", "Git 对象类型")
        result[k] = stream.read(int(n))
        check(stream.read(1) == b"\n", "Git 对象边界")
    check(not stream.read() and sha(result["prediction"]) == HASH, "提交索引")
    return result


def local(root, key, name):
    check(key in KEYS and name in ("receipt.json", "maps.npz"), "非授权路径")
    path = root
    for part in (*Path(OUT).parts, key, name):
        path /= part
        check(not path.is_symlink() and not path.is_junction(), "链接越界")
    check(path.stat().st_nlink == 1, "链接文件")
    return path.read_bytes()


def verified_maps(blob, ids):
    with ZipFile(io.BytesIO(blob)) as f:
        check(sorted(f.namelist()) == sorted(k+".npy" for k in ids), "重复或缺失 NPZ 键")
        check(all(x.file_size < 1000000 for x in f.infolist()), "成员大小")
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        data = {k: f[k] for k in ids}
    for k, a in data.items():
        ident = sha(encoded([a.dtype.str, list(a.shape)])+a.tobytes(order="C"))
        check(ident == ids[k], k+" 数组签名")
    return data


def support(a, estimands):
    mask = np.isfinite(a["stereo"])
    for m in METHODS[1:]:
        mask &= a[m+"_inside"] & np.isfinite(a[m])
    for m in METHODS[2:]:
        mask &= a[m+"_usable"]
    check(mask.shape == (97, 97) and np.array_equal(mask, a["common"]), "共同域")
    check(np.isfinite(a["plane"]).all(), "斜面不完整")
    row, col = np.where(~mask)
    edge = np.hypot(np.maximum(abs(row-48)-1, 0), np.maximum(abs(col-48)-1, 0))
    dist = float(2*edge.min(initial=48))
    flags = {}
    for d in (30, 40, 50):
        for mode, shift in (("nominal", 0), ("guard", 50)):
            flags[mode+str(d)] = dist > .75*d+shift+np.sqrt(8.)*1.e-9
    for m in METHODS:
        t = estimands[m]
        check(t["n"] == int(mask.sum()) and abs(t["clearance_m"]-dist) < 1.e-8, m+" 净空")
        check(all(t[k] is bool(v) for k, v in flags.items()), m+" 连续支持")
        for d in (30, 40, 50):
            if flags[f"nominal{d}"]:
                check(mask.ravel()[disk(d).nodes].all(), "核支撑掩膜")
                check(abs(disk(d).signed(a[m])-t[f"d{d}_m"]) < 1.e-8, m+" 盘积分")
    return dist, flags


def cases(root):
    blobs = public()
    ledger = json.loads(blobs["prediction"])
    job = sha(encoded(ledger["job"]))
    addresses = [(d, i) for d, (first, n) in TRACKS.items() for i in range(first, first+n)]
    for key, (date, row), entry in zip(KEYS, addresses, ledger["records"], strict=True):
        b = entry["binding"]
        pos = b["position"]
        check(b["id"] == "E007" and b["role"] == "evaluation" and b["stage"] == "image-only"
              and b["sequence"] == int(key) and b["job_sha256"] == job and b["methods"] == list(METHODS)
              and b["masks"] == ["common", "fixed"] and b["axes"] == ["south", "east"]
              and b["height_unit"] == "m" and b["reference_radius_m"] == 1737400
              and b["step_m"] == 2 and b["shape"] == [97, 97] and b["frame"] == "MOON_ME_DE421"
              and (pos["date"], pos["row"]) == (date, str(row)), key+" 角色或顺序")
        blob = local(root, key, "receipt.json")
        check(blob == blobs[key] and sha(blob) == entry["receipt_sha256"], key+" 回执")
        receipt = json.loads(blob)
        check(receipt["key"] == key and receipt["signature"] == sha(encoded(b)), key+" 绑定")
        r, ids = receipt["result"], receipt["maps"]
        ok = r["status"] == "ok"
        check(entry["status"] == r["status"] and len(ids) == (32 if ok else 0) and
              entry["masks"] == {k: ids.get(k) for k in b["masks"]}, key+" 状态")
        a = verified_maps(local(root, key, "maps.npz"), ids)
        site = dict(key=key, date=date, row=row, status=r["status"], receipt_sha256=sha(blob),
                    common_sha256=ids.get("common"), array_count=len(ids), common_n=0,
                    clearance_m=None, nominal40=0, guard40=0, same_scales=0)
        estimates = r["estimands"].get("common")
        if ok:
            distance, flags = support(a, estimates)
            site.update(clearance_m=distance, common_n=int(a["common"].sum()),
                        nominal40=int(flags["nominal40"]), guard40=int(flags["guard40"]),
                        same_scales=int(all(flags[f"nominal{d}"] for d in (30, 40, 50))))
            check(not site["guard40"] or site["same_scales"], "压力域缺名义核")
        else:
            check(not estimates and not a, "拒判残留地图")
        yield site, pos, a, estimates
